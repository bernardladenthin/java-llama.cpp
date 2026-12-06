// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Builds the Android AAR artifacts for java-llama.cpp WITHOUT the Android Gradle
// Plugin and without an Android SDK:
//
//   net.ladenthin:llama-android          — the library + CPU backend modules (arm64-v8a, x86_64)
//   net.ladenthin:llama-android-opencl   — the OpenCL/Adreno backend module only (arm64-v8a),
//                                          depends on llama-android (the module is additive)
//
// An AAR is a documented zip (AndroidManifest.xml + classes.jar + jni/<abi>/ +
// proguard.txt + R.txt). AGP is only required to *consume* it — which the CI
// consumer smoke test does on a runner with the Android SDK. Building it here
// with plain Gradle means:
//   1. classes.jar carries the BYTE-IDENTICAL Maven-built core classes (no
//      recompilation, no Lombok/AGP coupling, no drift from the tested jar);
//      only module-info.class is stripped. The core jar carries no natives (they
//      ship as separate natives jars); here the .so files ship under jni/ instead —
//      LlamaLoader calls System.loadLibrary("jllama") first on Android, and
//      JNI_OnLoad then loads the ggml backend modules by soname (libggml-cpu-*.so,
//      the best one for the device; libggml-opencl.so if an app packages the
//      OpenCL AAR too) -- the modular natives of CLAUDE.md, "Modular natives".
//   2. The published POM says <packaging>aar</packaging>, which plain Maven
//      cannot produce — this is exactly how AGP-built libraries on Central
//      declare themselves, so `implementation("net.ladenthin:llama-android:V")`
//      resolves in any Android project without an @aar suffix.
//
// Version lockstep: the version and all mirrored dependency versions are parsed
// from the Maven poms at configure time. `mvn versions:set` (the documented bump
// procedure) is the only version edit point; this build follows automatically.
//
// Inputs expected before running the aar tasks (fail-loud checks below):
//   ../llama/target/llama-<version>.jar       mvn -pl llama -am -DskipTests package
//   natives/cpu/arm64-v8a/*.so                CI artifact natives-cpu-android-aarch64
//   natives/cpu/x86_64/*.so                   CI artifact natives-cpu-android-x86-64
//   natives/opencl/arm64-v8a/libggml-opencl.so  CI artifact natives-opencl-android-aarch64
// Each natives/<flavor>/<abi>/ holds the .so files of one natives-* artifact
// (libjllama.so, libggml.so, libggml-base.so, libggml-rpc.so and the
// libggml-cpu-<variant>.so modules for cpu; the one module for opencl); the
// jllama-*.txt lists next to them are desktop-loader input and stay out of the AAR.

import org.w3c.dom.Document
import org.w3c.dom.Element
import org.w3c.dom.Node
import javax.xml.parsers.DocumentBuilderFactory

plugins {
    base
    `java-base`
    `maven-publish`
    signing
}

// ---------------------------------------------------------------------------
// Single-source-of-truth version/metadata parsing from the Maven reactor poms.
// ---------------------------------------------------------------------------

fun parsePom(path: String): Document {
    val factory = DocumentBuilderFactory.newInstance()
    factory.isNamespaceAware = false
    return factory.newDocumentBuilder().parse(file(path))
}

fun directChildText(element: Element, tag: String): String? {
    val children = element.childNodes
    for (i in 0 until children.length) {
        val node = children.item(i)
        if (node.nodeType == Node.ELEMENT_NODE && node.nodeName == tag) {
            return node.textContent.trim()
        }
    }
    return null
}

fun directChildElement(element: Element, tag: String): Element? {
    val children = element.childNodes
    for (i in 0 until children.length) {
        val node = children.item(i)
        if (node.nodeType == Node.ELEMENT_NODE && node.nodeName == tag) {
            return node as Element
        }
    }
    return null
}

val rootPom = parsePom("../pom.xml")
val corePom = parsePom("../llama/pom.xml")

val reactorVersion = directChildText(rootPom.documentElement, "version")
    ?: error("No <version> found in ../pom.xml — the root reactor pom must declare the version")

// Reads a dependency version the AAR pom has to mirror. It follows Maven's own inheritance: the
// property may sit in llama/pom.xml or in the parent it inherits from, and a version shared by more
// than one module belongs in the parent -- jackson.version moved there when the parent gained a
// dependencyManagement importing jackson-bom (to pin the whole family for llama-langchain4j, which
// pulled an older jackson-core transitively past an advisory). Looking only in the core pom made
// this build fail loud with "Property <jackson.version> not found", which is the check working: the
// AAR's pom must stay in lockstep with the core, and a property that moved is exactly the silent
// drift it guards against. Resolving it through the parent keeps one source of truth instead of
// restoring a duplicate that would drift the next time.
fun coreProperty(name: String): String {
    val coreProperties = directChildElement(corePom.documentElement, "properties")
    val fromCore = coreProperties?.let { directChildText(it, name) }
    if (fromCore != null) {
        return fromCore
    }
    val rootProperties = directChildElement(rootPom.documentElement, "properties")
    val fromRoot = rootProperties?.let { directChildText(it, name) }
    if (fromRoot != null) {
        return fromRoot
    }
    error(
        "Property <" + name + "> not found in ../llama/pom.xml or ../pom.xml <properties> — keep the"
            + " AAR pom dependencies in lockstep with the core"
    )
}

// The core's compile-scope dependencies (no <scope> or <scope>compile</scope>, not optional) as
// (groupId, artifactId, version) -- exactly what a Maven consumer of net.ladenthin:llama gets, and
// therefore what the AAR pom mirrors. Scopes are read here as well as versions: the 6.0.0 AAR poms
// were written from a hand-kept list and shipped checker-qual at compile scope although the core
// keeps it provided (its classes are major 55, CLAUDE.md "Java 8 bytecode floor"); the versions were
// derived and stayed right, the scopes were not and drifted. Provided (lombok, checker-qual,
// animal-sniffer), runtime (the JVM-only slf4j-simple binding: Android consumers pick their own,
// e.g. slf4j-android, or run with the no-op one) and test dependencies are not mirrored. The
// published poms are checked against the core pom in CI (.github/verify-aar-poms.py).
fun coreCompileDependencies(): List<Triple<String, String, String>> {
    val coreDependencies = directChildElement(corePom.documentElement, "dependencies")
        ?: error("No <dependencies> found in ../llama/pom.xml")
    val result = mutableListOf<Triple<String, String, String>>()
    val children = coreDependencies.childNodes
    for (i in 0 until children.length) {
        val node = children.item(i)
        if (node.nodeType != Node.ELEMENT_NODE || node.nodeName != "dependency") {
            continue
        }
        val dependency = node as Element
        val scope = directChildText(dependency, "scope") ?: "compile"
        if (scope != "compile" || directChildText(dependency, "optional") == "true") {
            continue
        }
        val groupId = directChildText(dependency, "groupId") ?: error("A core dependency has no <groupId>")
        val artifactId = directChildText(dependency, "artifactId") ?: error("$groupId: no <artifactId>")
        val version = directChildText(dependency, "version")
            ?: error("$groupId:$artifactId has no <version> in ../llama/pom.xml -- the AAR pom needs an explicit one")
        val property = Regex("""\$\{([^}]+)}""").matchEntire(version)?.groupValues?.get(1)
        result += Triple(groupId, artifactId, if (property != null) coreProperty(property) else version)
    }
    if (result.isEmpty()) {
        error("No compile-scope dependency found in ../llama/pom.xml -- the parsing is broken, not the pom")
    }
    return result
}

group = "net.ladenthin"
version = reactorVersion

val coreJarFile = file("../llama/target/llama-$reactorVersion.jar")

// ---------------------------------------------------------------------------
// AAR content tasks.
// ---------------------------------------------------------------------------

// The Android-only classes of this artifact (src/main/java): the glue between the core's
// interfaces and the platform -- today MediaRetrieverVideoDecoder, the video decoder over
// android.media.MediaMetadataRetriever. They need the platform's classes to compile against, so
// this build needs an Android SDK with one platform of API 28 or newer (android.jar; nothing else
// of the SDK, and still no AGP): ANDROID_HOME or ANDROID_SDK_ROOT, as every Android build sets it,
// or -PandroidJar=<path to an android.jar>.
fun androidJar(): File {
    (findProperty("androidJar") as String?)?.let { return file(it) }
    val sdk = System.getenv("ANDROID_HOME") ?: System.getenv("ANDROID_SDK_ROOT")
        ?: throw GradleException(
            "No Android SDK: set ANDROID_HOME (or ANDROID_SDK_ROOT), or pass -PandroidJar=<android.jar>. " +
                "The llama-android classes are compiled against the platform."
        )
    // "android-36", and since the minor API levels also "android-36.1" or "android-37.0" (what
    // sdkmanager installs "platforms;android-37.0" as): the major level decides the floor, the
    // minor one breaks a tie
    val platformName = Regex("""android-(\d+)(?:\.(\d+))?""")
    val platforms = File(sdk, "platforms").listFiles { dir -> File(dir, "android.jar").isFile }
        ?.mapNotNull { dir ->
            platformName.matchEntire(dir.name)?.let { m ->
                Pair(m.groupValues[1].toInt(), m.groupValues[2].toIntOrNull() ?: 0) to dir
            }
        }
        ?.filter { it.first.first >= 28 }
        ?: emptyList()
    val newest = platforms.maxWithOrNull(compareBy({ it.first.first }, { it.first.second }))
        ?: throw GradleException("No platform of API 28 or newer under $sdk/platforms (need its android.jar)")
    return File(newest.second, "android.jar")
}

val compileAndroidClasses = tasks.register<JavaCompile>("compileAndroidClasses") {
    description = "Compiles the Android-only classes against the core jar and the platform's android.jar."
    source = fileTree("src/main/java")
    destinationDirectory.set(layout.buildDirectory.dir("intermediates/android-classes"))
    // Java 8 class files, like the core's: an app's D8 takes them at any minSdk this AAR allows.
    options.release.set(8)
    options.encoding = "UTF-8"
    // -options: javac warns that release 8 is on its way out. -classfile: the core's classes carry
    // the Checker Framework's qualifiers, which are not on this classpath (provided scope there).
    options.compilerArgs.addAll(listOf("-Xlint:all,-options,-classfile", "-Werror"))
    doFirst {
        require(coreJarFile.isFile) {
            "Core jar not found: $coreJarFile — build it first: mvn -pl llama -am -DskipTests package (from the repo root)"
        }
    }
    classpath = files(coreJarFile, provider { androidJar() })
}

// The AAR classes.jar: the Maven-built core jar (classes only since 6.0.0 -- the natives
// ship as separate natives jars, the Android .so under jni/ here) minus module-info.class
// (D8 does not accept JPMS descriptors in classes.jar) and the Maven descriptor, plus the
// Android-only classes above.
val coreClassesJar = tasks.register<Jar>("coreClassesJar") {
    description = "Repackages the Maven-built core classes as the AAR classes.jar payload."
    archiveBaseName.set("classes-payload")
    destinationDirectory.set(layout.buildDirectory.dir("intermediates"))
    isPreserveFileTimestamps = false
    isReproducibleFileOrder = true
    doFirst {
        require(coreJarFile.isFile) {
            "Core jar not found: $coreJarFile — build it first: mvn -pl llama -am -DskipTests package (from the repo root)"
        }
    }
    from(zipTree(coreJarFile)) {
        exclude("module-info.class")
        exclude("META-INF/maven/**")
    }
    // the class directory, not the task: its outputs include Gradle's previous-compilation-data.bin
    // (incremental state), which shipped in every CPU AAR's classes.jar until 2026-12-06 (TODO A2)
    from(compileAndroidClasses.flatMap { it.destinationDirectory })
    // The license texts of the code compiled into the .so files under jni/ (llama/legal/natives/,
    // NOTICE.md there). A path of this artifact's own: AGP merges the java resources of every
    // classes.jar into the APK and fails on two equal paths, and the OpenCL AAR carries the same set.
    from("../llama/legal/natives") { into("META-INF/third-party/llama-android/natives") }
}

// The additive OpenCL AAR gets its Java API through the CPU AAR dependency. A second copy
// of these classes would make D8/R8 reject that dependency graph as duplicate definitions.
val moduleClassesJar = tasks.register<Jar>("moduleClassesJar") {
    description = "Class-free classes.jar for the native-only OpenCL add-on (its license texts only)."
    archiveBaseName.set("module-classes-payload")
    destinationDirectory.set(layout.buildDirectory.dir("intermediates"))
    isPreserveFileTimestamps = false
    isReproducibleFileOrder = true
    from("../llama/legal/natives") { into("META-INF/third-party/llama-android-opencl/natives") }
}

// AGP-built AARs always carry an R.txt (empty for resource-less libraries).
val generateRTxt = tasks.register("generateRTxt") {
    val rTxt = layout.buildDirectory.file("intermediates/R.txt")
    outputs.file(rTxt)
    doLast { rTxt.get().asFile.writeText("") }
}

val sourcesJar = tasks.register<Jar>("sourcesJar") {
    description = "Core Java sources and this artifact's own (Central requires a -sources jar per artifact)."
    archiveClassifier.set("sources")
    // `java-base` points every Jar task at build/libs; the release collection
    // (.github/release-assets.json) reads these two from build/distributions.
    destinationDirectory.set(base.distsDirectory)
    isPreserveFileTimestamps = false
    isReproducibleFileOrder = true
    from("../llama/src/main/java") {
        exclude("module-info.java")
    }
    from("src/main/java")
}

val javadocJar = tasks.register<Jar>("javadocJar") {
    description = "Javadoc placeholder jar (Central requires a -javadoc jar per artifact; " +
            "the full javadoc ships with net.ladenthin:llama, whose classes this AAR repackages)."
    archiveClassifier.set("javadoc")
    destinationDirectory.set(base.distsDirectory)
    val readme = layout.buildDirectory.file("intermediates/javadoc-readme/README.txt")
    doFirst {
        val file = readme.get().asFile
        file.parentFile.mkdirs()
        file.writeText(
            "This artifact repackages the net.ladenthin:llama classes for Android.\n" +
                    "The full javadoc is published with net.ladenthin:llama:$reactorVersion (classifier 'javadoc')\n" +
                    "and online via javadoc.io.\n"
        )
    }
    from(readme.map { it.asFile.parentFile })
}

fun registerAarTask(
    taskName: String,
    artifactBase: String,
    manifestPackage: String,
    nativesSubdir: String,
    requiredAbis: List<String>,
    requiredLibrary: String,
    classesJar: TaskProvider<Jar>,
    // the device libraries the AAR's modules open (uses-native-library): an app targeting Android 12 or
    // newer is given a vendor library only when its manifest names it (TODO A1)
    vendorLibraries: List<String> = emptyList()
) =
    tasks.register<Zip>(taskName) {
        description = "Assembles $artifactBase-$reactorVersion.aar with natives/$nativesSubdir."
        archiveBaseName.set(artifactBase)
        archiveVersion.set(reactorVersion)
        archiveExtension.set("aar")
        destinationDirectory.set(layout.buildDirectory.dir("aar"))
        isPreserveFileTimestamps = false
        isReproducibleFileOrder = true
        val nativesDir = file("natives/$nativesSubdir")
        inputs.property("manifestPackage", manifestPackage)
        doFirst {
            // Fail-loud per ABI: a missing staging copy must never silently produce an
            // AAR that lacks an advertised ABI (emulator/x86_64 consumers would crash
            // at load time instead). The check names the file that makes the flavor
            // what it is; the CI job validates the complete set (publish.yml).
            for (abi in requiredAbis) {
                val so = File(nativesDir, "$abi/$requiredLibrary")
                require(so.isFile) {
                    "Missing Android native library: $so — stage the CI-built .so files there " +
                            "(artifacts 'natives-cpu-android-aarch64' / 'natives-cpu-android-x86-64' " +
                            "for cpu, 'natives-opencl-android-aarch64' for opencl; the artifact tree is " +
                            "<OS>/<arch>/<backend>/*.so, e.g. Linux-Android/aarch64/cpu/libjllama.so)"
                }
            }
        }
        // Plain-Gradle AARs declare their namespace through the manifest package.
        // CPU and additive OpenCL are consumed together, so AGP requires distinct
        // packages even though OpenCL has no Java classes or Android resources.
        from("src/main/AndroidManifest.xml") {
            val application = if (vendorLibraries.isEmpty()) "" else vendorLibraries.joinToString(
                separator = "\n",
                prefix = "<application>\n",
                postfix = "\n    </application>"
            ) { "        <uses-native-library android:name=\"$it\" android:required=\"false\" />" }
            expand(mapOf("aarPackage" to manifestPackage, "application" to application))
        }
        from(classesJar) { rename { "classes.jar" } }
        from("consumer-proguard.txt") { rename { "proguard.txt" } }
        from(generateRTxt)
        // Only the libraries: the jllama-build.txt / jllama-files.txt lists a natives artifact
        // carries are read by the desktop loader (natives jars), not by System.loadLibrary.
        from(nativesDir) {
            into("jni")
            include("**/*.so")
        }
    }

// CPU AAR is multi-ABI: arm64-v8a for devices, x86_64 for emulators / x86_64 Android
// hardware (Chromebooks etc.). App bundles split per ABI, so phones download only arm64.
// The OpenCL flavor stays arm64-only (Adreno = Qualcomm ARM hardware) and holds the
// OpenCL backend module alone -- libjllama.so and the CPU modules come from the CPU AAR
// it depends on, so an app's jni/arm64-v8a/ ends up with both sets side by side.
val aarCpu = registerAarTask("aarCpu", "llama-android", "net.ladenthin.llama.android", "cpu", listOf("arm64-v8a", "x86_64"), "libjllama.so", coreClassesJar)
val aarOpencl = registerAarTask("aarOpencl", "llama-android-opencl", "net.ladenthin.llama.android.opencl", "opencl", listOf("arm64-v8a"), "libggml-opencl.so", moduleClassesJar, listOf("libOpenCL.so"))

// ---------------------------------------------------------------------------
// Publishing: POM <packaging>aar</packaging> + mirrored core dependencies.
// ---------------------------------------------------------------------------

// Suppress Gradle Module Metadata: consumers must resolve via the POM
// (<packaging>aar</packaging> → .aar artifact), the exact mechanism every
// pre-GMM Android library on Central uses. Ad-hoc-artifact GMM would lack the
// variant attributes AGP expects and could confuse resolution.
tasks.withType<GenerateModuleMetadata>().configureEach { enabled = false }

fun org.gradle.api.publish.maven.MavenPom.commonMetadata(
    artifactDisplayName: String,
    descriptionText: String,
    dependsOnCpuAar: Boolean
) {
    name.set(artifactDisplayName)
    description.set(descriptionText)
    url.set("https://github.com/bernardladenthin/java-llama.cpp")
    licenses {
        license {
            name.set("MIT License")
            url.set("https://opensource.org/licenses/MIT")
        }
    }
    developers {
        developer {
            id.set("bernardladenthin")
            name.set("Bernard Ladenthin")
            email.set("bernard.ladenthin@gmail.com")
        }
    }
    scm {
        connection.set("scm:git:git://github.com/bernardladenthin/java-llama.cpp.git")
        developerConnection.set("scm:git:ssh://github.com:bernardladenthin/java-llama.cpp.git")
        url.set("https://github.com/bernardladenthin/java-llama.cpp")
    }
    // Mirror the core's compile-scope dependencies (the AAR repackages those
    // classes, so their imports must resolve on the consumer classpath). The list
    // is read from llama/pom.xml, scopes included -- see coreCompileDependencies.
    withXml {
        val dependencies = asNode().appendNode("dependencies")
        for ((groupId, artifactId, version) in coreCompileDependencies()) {
            val node = dependencies.appendNode("dependency")
            node.appendNode("groupId", groupId)
            node.appendNode("artifactId", artifactId)
            node.appendNode("version", version)
            node.appendNode("scope", "compile")
        }
        if (dependsOnCpuAar) {
            // The OpenCL AAR is one backend module; the library it plugs into is the CPU AAR
            // of the same version (type aar, so AGP merges both jni/ trees into the APK).
            val node = dependencies.appendNode("dependency")
            node.appendNode("groupId", "net.ladenthin")
            node.appendNode("artifactId", "llama-android")
            node.appendNode("version", reactorVersion)
            node.appendNode("type", "aar")
            node.appendNode("scope", "compile")
        }
    }
}

publishing {
    publications {
        create<MavenPublication>("llamaAndroid") {
            artifactId = "llama-android"
            artifact(aarCpu)
            artifact(sourcesJar)
            artifact(javadocJar)
            pom.packaging = "aar"
            pom.commonMetadata(
                "llama-android",
                "Android AAR for java-llama.cpp: the net.ladenthin:llama Java API with the native library " +
                        "and the ggml CPU backend modules (arm64-v8a, x86_64) packaged under jni/, " +
                        "consumer R8/ProGuard rules, and minSdk 28.",
                dependsOnCpuAar = false
            )
        }
        create<MavenPublication>("llamaAndroidOpencl") {
            artifactId = "llama-android-opencl"
            artifact(aarOpencl)
            artifact(sourcesJar)
            artifact(javadocJar)
            pom.packaging = "aar"
            pom.commonMetadata(
                "llama-android-opencl",
                "Android AAR for java-llama.cpp: the ggml OpenCL backend module (Adreno-tuned kernels, " +
                        "arm64-v8a) packaged under jni/, additive to net.ladenthin:llama-android, which it " +
                        "depends on; needs the device's OpenCL ICD.",
                dependsOnCpuAar = true
            )
        }
    }
    repositories {
        // Local staging repo in Maven layout — CI zips this into a Central
        // Portal bundle for releases, and it doubles as the inspection target
        // for the structural AAR checks.
        maven {
            name = "staging"
            url = uri(layout.buildDirectory.dir("staging-repo"))
        }
        // Central Portal snapshot repository — plain Maven layout, token auth.
        // Only wired when CI provides the credentials.
        val centralUsername = System.getenv("CENTRAL_USERNAME")
        val centralPassword = System.getenv("CENTRAL_PASSWORD")
        if (centralUsername != null && centralPassword != null) {
            maven {
                name = "centralSnapshots"
                url = uri("https://central.sonatype.com/repository/maven-snapshots/")
                credentials {
                    username = centralUsername
                    password = centralPassword
                }
            }
        }
    }
}

// Sign only when CI provides the key (same GPG key the Maven release uses).
val signingKey = System.getenv("MAVEN_GPG_PRIVATE_KEY")
val signingPassphrase = System.getenv("MAVEN_GPG_PASSPHRASE")
// The signing (sub)key id (e.g. 07D2D767). When set, Gradle selects that key
// instead of the primary. This key's signing capability lives on a 4096-bit
// subkey; gpg (maven-gpg-plugin) auto-selects it, but the 2-arg
// useInMemoryPgpKeys picks the primary — whose secret this BouncyCastle can't
// unlock, failing with a null PGPPrivateKey. Selecting the subkey by id fixes it.
val signingKeyId = System.getenv("MAVEN_GPG_KEY_ID")
if (signingKey != null) {
    signing {
        if (!signingKeyId.isNullOrBlank()) {
            useInMemoryPgpKeys(signingKeyId, signingKey, signingPassphrase ?: "")
        } else {
            useInMemoryPgpKeys(signingKey, signingPassphrase ?: "")
        }
        sign(publishing.publications)
    }
}

// The two publications (llamaAndroid / llamaAndroidOpencl) share the SAME sourcesJar/javadocJar,
// so signing produces those shared *.asc files: e.g. the OpenCL publish task reads the CPU
// publication's Sign output without an inferred dependency, which Gradle 8's task-output
// validation rejects as an "implicit dependency" (fails: ":publishLlamaAndroidOpencl…" uses the
// output of ":signLlamaAndroidPublication"). Make every publish task depend on every signing task
// so the ordering is explicit. No-op when signing is off (tasks.withType<Sign>() is then empty).
tasks.withType<org.gradle.api.publish.maven.tasks.AbstractPublishToMaven>().configureEach {
    dependsOn(tasks.withType<org.gradle.plugins.signing.Sign>())
}
