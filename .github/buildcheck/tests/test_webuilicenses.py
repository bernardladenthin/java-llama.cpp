# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The WebUI npm license texts: closure over the lockfile, texts from tarballs, the staleness check."""

import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from buildcheck import webuilicenses


def tarball(files, root="package"):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for name, content in files.items():
            raw = content.encode("utf-8")
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    return data.getvalue()


class WebuiLicensesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ui = Path(self.temp.name) / "ui"
        (self.ui / "src/lib").mkdir(parents=True)
        (self.ui / "src/lib/app.ts").write_text(
            "import { a } from 'alpha';\nimport type { T } from 'typesonly';\nimport './local';\n")
        (self.ui / "src/lib/app.test.ts").write_text("import { t } from 'testonly';\n")
        lock = {"packages": {
            "": {},
            "node_modules/alpha": {"version": "1.0.0", "license": "MIT", "dependencies": {"beta": "^2"},
                                   "resolved": "https://registry.npmjs.org/alpha/-/alpha-1.0.0.tgz"},
            "node_modules/beta": {"version": "2.0.0", "license": "ISC", "dependencies": {"@types/x": "*"},
                                  "resolved": "https://registry.npmjs.org/beta/-/beta-2.0.0.tgz"},
            "node_modules/alpha/node_modules/beta": {"version": "2.0.0", "license": "ISC",
                                                     "resolved": "https://registry.npmjs.org/beta/-/beta-2.0.0.tgz"},
            "node_modules/@types/x": {"version": "1.0.0", "license": "MIT",
                                      "resolved": "https://registry.npmjs.org/@types/x/-/x-1.0.0.tgz"},
            "node_modules/typesonly": {"version": "1.0.0", "resolved": "https://registry.npmjs.org/t.tgz"},
            "node_modules/testonly": {"version": "1.0.0", "resolved": "https://registry.npmjs.org/t.tgz"},
            "node_modules/svelte": {"version": "5.0.0", "license": "MIT",
                                    "resolved": "https://registry.npmjs.org/svelte/-/svelte-5.0.0.tgz"},
        }}
        (self.ui / "package-lock.json").write_text(json.dumps(lock))
        self.out = Path(self.temp.name) / "out"

    def test_closure_follows_runtime_imports_and_drops_types_tests_and_duplicates(self):
        lock = json.loads((self.ui / "package-lock.json").read_text())
        names = [p["name"] for p in webuilicenses.closure(lock, webuilicenses.imports(self.ui))]
        self.assertEqual(names, ["alpha", "beta", "svelte"])

    def test_generate_writes_the_tarball_texts_and_the_declared_license_of_the_rest(self):
        tarballs = {
            "https://registry.npmjs.org/alpha/-/alpha-1.0.0.tgz": tarball({"LICENSE": "alpha license",
                                                                           "lib/LICENSE": "nested"}),
            "https://registry.npmjs.org/beta/-/beta-2.0.0.tgz": tarball(
                {"package.json": json.dumps({"author": {"name": "Beta Author"}})}),
            "https://registry.npmjs.org/svelte/-/svelte-5.0.0.tgz": tarball({"LICENSE.md": "svelte"}, root="svelte"),
        }
        webuilicenses.generate(self.ui, self.out, fetch=tarballs.__getitem__, workers=1)
        text = (self.out / "THIRD-PARTY-LICENSES.txt").read_text(encoding="utf-8")
        self.assertIn("alpha@1.0.0 (MIT): LICENSE\n", text)
        self.assertIn("alpha license", text)
        self.assertNotIn("nested", text)
        self.assertIn("License (package.json): ISC", text)
        self.assertIn("Author (package.json): Beta Author", text)
        self.assertIn("svelte@5.0.0 (MIT): LICENSE.md", text)
        # beta ships no license file: the full ISC text follows, once.
        isc = (webuilicenses.SPDX_TEXTS / "ISC.txt").read_text(encoding="utf-8").strip()
        self.assertIn("License text ISC (for the packages above marked (declared in package.json))", text)
        self.assertEqual(text.count(isc.splitlines()[-1]), 1)
        self.assertNotIn("License text MIT", text)
        self.assertEqual(webuilicenses.check(self.ui, self.out), [])

    def generated(self):
        tarballs = {
            "https://registry.npmjs.org/alpha/-/alpha-1.0.0.tgz": tarball({"LICENSE": "alpha license"}),
            "https://registry.npmjs.org/beta/-/beta-2.0.0.tgz": tarball({"LICENSE": "beta license"}),
            "https://registry.npmjs.org/svelte/-/svelte-5.0.0.tgz": tarball({"LICENSE": "svelte"}),
            "https://registry.npmjs.org/t.tgz": tarball({"LICENSE": "t"}),
        }
        webuilicenses.generate(self.ui, self.out, fetch=tarballs.__getitem__, workers=1)
        self.assertEqual(webuilicenses.check(self.ui, self.out), [])

    def test_check_reports_a_changed_lockfile(self):
        self.generated()
        (self.out / "LOCKFILE.sha256").write_text("0" * 64 + "  ui/apps/chat/package-lock.json\n")
        problems = webuilicenses.check(self.ui, self.out)
        self.assertEqual(len(problems), 1)
        self.assertIn("webui-licenses.py generate", problems[0])

    def test_the_lockfile_digest_does_not_depend_on_the_line_ends(self):
        lock = self.ui / "package-lock.json"
        lf = (json.dumps(json.loads(lock.read_text(encoding="utf-8")), indent=2) + "\n").encode("utf-8")
        lock.write_bytes(lf)
        digest = webuilicenses.lockfile_digest(self.ui)
        lock.write_bytes(lf.replace(b"\n", b"\r\n"))
        self.assertEqual(webuilicenses.lockfile_digest(self.ui), digest)

    def test_check_reports_a_new_import_of_a_package_the_lockfile_already_had(self):
        self.generated()
        (self.ui / "src/lib/more.ts").write_text("import { t } from 'testonly';\n")
        problems = webuilicenses.check(self.ui, self.out)
        self.assertEqual(len(problems), 1)
        self.assertIn("1 package(s) the WebUI sources can reach are not in packages.csv (testonly@1.0.0)",
                      problems[0])

    def test_the_llama_ui_sources_next_to_the_app_are_imports_too(self):
        # b12480: ui/apps/chat compiles ui/lib/ui/src/lib, which imports from the app's node_modules.
        app = Path(self.temp.name) / "ui" / "apps" / "chat"
        library = Path(self.temp.name) / "ui" / "lib" / "ui" / "src" / "lib"
        (app / "src").mkdir(parents=True)
        library.mkdir(parents=True)
        (app / "package-lock.json").write_text((self.ui / "package-lock.json").read_text())
        (app / "src/app.ts").write_text("import { a } from 'alpha';\n")
        (library / "index.ts").write_text("import { t } from 'testonly';\n")
        (library / "format.spec.ts").write_text("import { x } from 'typesonly';\n")
        lock = json.loads((app / "package-lock.json").read_text())
        names = [p["name"] for p in webuilicenses.closure(lock, webuilicenses.imports(app))]
        self.assertEqual(names, ["alpha", "beta", "svelte", "testonly"])

    def test_the_llama_voice_sources_next_to_the_app_are_imports_too(self):
        # b12587: ui/apps/chat compiles ui/lib/voice/src through two vite aliases; its imports resolve
        # from the app's node_modules as Llama UI's do.
        app = Path(self.temp.name) / "ui" / "apps" / "chat"
        voice = Path(self.temp.name) / "ui" / "lib" / "voice" / "src"
        (app / "src").mkdir(parents=True)
        (voice / "svelte").mkdir(parents=True)
        (app / "package-lock.json").write_text((self.ui / "package-lock.json").read_text())
        (app / "src/app.ts").write_text("import { a } from 'alpha';\n")
        (voice / "index.ts").write_text("export { capture } from './capture';\n")
        (voice / "svelte" / "recorder.svelte.ts").write_text("import { t } from 'testonly';\n")
        (voice / "capture.test.ts").write_text("import { x } from 'typesonly';\n")
        self.assertEqual(webuilicenses.source_dirs(app), [app / "src", voice])
        lock = json.loads((app / "package-lock.json").read_text())
        names = [p["name"] for p in webuilicenses.closure(lock, webuilicenses.imports(app))]
        self.assertEqual(names, ["alpha", "beta", "svelte", "testonly"])

    def test_the_llama_harness_sources_next_to_the_app_are_imports_too(self):
        # b12688: ui/apps/chat compiles ui/lib/harness/src through a vite alias; its imports resolve
        # from the app's node_modules as Llama Voice's do, and the folder comes after the others.
        app = Path(self.temp.name) / "ui" / "apps" / "chat"
        lib = Path(self.temp.name) / "ui" / "lib"
        voice = lib / "voice" / "src"
        harness = lib / "harness" / "src"
        (app / "src").mkdir(parents=True)
        voice.mkdir(parents=True)
        (harness / "trace").mkdir(parents=True)
        (app / "package-lock.json").write_text((self.ui / "package-lock.json").read_text())
        (app / "src/app.ts").write_text("import { a } from 'alpha';\n")
        (voice / "index.ts").write_text("export const voice = 1;\n")
        (harness / "index.ts").write_text("export { run } from './harness';\n")
        (harness / "trace" / "phrasing.ts").write_text("import { t } from 'testonly';\n")
        (harness / "harness.test.ts").write_text("import { x } from 'typesonly';\n")
        self.assertEqual(webuilicenses.source_dirs(app), [app / "src", voice, harness])
        lock = json.loads((app / "package-lock.json").read_text())
        names = [p["name"] for p in webuilicenses.closure(lock, webuilicenses.imports(app))]
        self.assertEqual(names, ["alpha", "beta", "svelte", "testonly"])

    def test_the_llama_hugging_face_sources_next_to_the_app_are_imports_too(self):
        # b12811: ui/apps/chat compiles ui/lib/huggingface/src through a vite alias; its imports resolve
        # from the app's node_modules as the other libraries' do, and the folder comes last.
        app = Path(self.temp.name) / "ui" / "apps" / "chat"
        lib = Path(self.temp.name) / "ui" / "lib"
        harness = lib / "harness" / "src"
        huggingface = lib / "huggingface" / "src"
        (app / "src").mkdir(parents=True)
        harness.mkdir(parents=True)
        (huggingface / "svelte").mkdir(parents=True)
        (app / "package-lock.json").write_text((self.ui / "package-lock.json").read_text())
        (app / "src/app.ts").write_text("import { a } from 'alpha';\n")
        (harness / "index.ts").write_text("export const run = 1;\n")
        (huggingface / "index.ts").write_text("export { share } from './share';\n")
        (huggingface / "svelte" / "account.svelte.ts").write_text("import { t } from 'testonly';\n")
        (huggingface / "share.test.ts").write_text("import { x } from 'typesonly';\n")
        self.assertEqual(webuilicenses.source_dirs(app), [app / "src", harness, huggingface])
        lock = json.loads((app / "package-lock.json").read_text())
        names = [p["name"] for p in webuilicenses.closure(lock, webuilicenses.imports(app))]
        self.assertEqual(names, ["alpha", "beta", "svelte", "testonly"])

    def test_the_llama_mcp_sources_next_to_the_app_are_imports_too(self):
        # b13100: ui/apps/chat compiles ui/lib/mcp/src (the MCP client) through a vite alias; it imports the
        # MCP SDK, which resolves from the app's node_modules, and the folder comes last.
        app = Path(self.temp.name) / "ui" / "apps" / "chat"
        lib = Path(self.temp.name) / "ui" / "lib"
        huggingface = lib / "huggingface" / "src"
        mcp = lib / "mcp" / "src"
        (app / "src").mkdir(parents=True)
        huggingface.mkdir(parents=True)
        (mcp / "oauth").mkdir(parents=True)
        (app / "package-lock.json").write_text((self.ui / "package-lock.json").read_text())
        (app / "src/app.ts").write_text("import { a } from 'alpha';\n")
        (huggingface / "index.ts").write_text("export const share = 1;\n")
        (mcp / "index.ts").write_text("export { connect } from './client';\n")
        (mcp / "oauth" / "flow.ts").write_text("import { t } from 'testonly';\n")
        (mcp / "client.test.ts").write_text("import { x } from 'typesonly';\n")
        self.assertEqual(webuilicenses.source_dirs(app), [app / "src", huggingface, mcp])
        lock = json.loads((app / "package-lock.json").read_text())
        names = [p["name"] for p in webuilicenses.closure(lock, webuilicenses.imports(app))]
        self.assertEqual(names, ["alpha", "beta", "svelte", "testonly"])

    def test_check_reports_a_listed_file_without_its_section(self):
        self.generated()
        path = self.out / "THIRD-PARTY-LICENSES.txt"
        path.write_text(path.read_text(encoding="utf-8").replace("beta@2.0.0 (ISC): LICENSE", "beta"),
                        encoding="utf-8")
        self.assertEqual(webuilicenses.check(self.ui, self.out),
                         ["beta@2.0.0: no section for LICENSE in THIRD-PARTY-LICENSES.txt"])

    def test_check_reports_a_declared_only_license_without_its_text(self):
        tarballs = {
            "https://registry.npmjs.org/alpha/-/alpha-1.0.0.tgz": tarball({"LICENSE": "alpha license"}),
            "https://registry.npmjs.org/beta/-/beta-2.0.0.tgz": tarball({"index.js": ""}),
            "https://registry.npmjs.org/svelte/-/svelte-5.0.0.tgz": tarball({"LICENSE": "svelte"}),
        }
        webuilicenses.generate(self.ui, self.out, fetch=tarballs.__getitem__, workers=1)
        path = self.out / "THIRD-PARTY-LICENSES.txt"
        text = path.read_text(encoding="utf-8")
        path.write_text(text[:text.index("\n" + "=" * 78 + "\nLicense text ISC")] + "\n", encoding="utf-8")
        self.assertEqual(webuilicenses.check(self.ui, self.out),
                         ["no ISC license text in THIRD-PARTY-LICENSES.txt for the packages that only declare it"])

    def test_generate_refuses_a_package_without_a_license_file_or_a_declared_license(self):
        lock = json.loads((self.ui / "package-lock.json").read_text())
        for key in ("node_modules/beta", "node_modules/alpha/node_modules/beta"):
            del lock["packages"][key]["license"]
        (self.ui / "package-lock.json").write_text(json.dumps(lock))
        tarballs = {
            "https://registry.npmjs.org/alpha/-/alpha-1.0.0.tgz": tarball({"LICENSE": "alpha license"}),
            "https://registry.npmjs.org/beta/-/beta-2.0.0.tgz": tarball({"index.js": ""}),
            "https://registry.npmjs.org/svelte/-/svelte-5.0.0.tgz": tarball({"LICENSE": "svelte"}),
        }
        with self.assertRaisesRegex(ValueError, "declares no license: beta@2.0.0"):
            webuilicenses.generate(self.ui, self.out, fetch=tarballs.__getitem__, workers=1)
        self.assertFalse(self.out.exists())

    def test_a_github_commit_dependency_is_read_from_the_archive_of_that_commit(self):
        sha = "f05540643c1ca2a18d732ed6491c839686da9a3a"
        archive = f"https://codeload.github.com/ggml-org/llama-brand/tar.gz/{sha}"
        for resolved in (f"git+ssh://git@github.com/ggml-org/llama-brand.git#{sha}",
                         f"git+https://github.com/ggml-org/llama-brand.git#{sha}",
                         f"git+ssh://git@github.com/ggml-org/llama-brand#{sha}",
                         archive):
            self.assertEqual(webuilicenses.tarball_url({"name": "llama-brand", "version": "0.1.0",
                                                        "resolved": resolved}), archive)

    def with_a_github_dependency(self):
        """The fixture's lockfile plus a package npm resolved from a GitHub commit, imported by the UI."""
        sha = "f05540643c1ca2a18d732ed6491c839686da9a3a"
        lock = json.loads((self.ui / "package-lock.json").read_text())
        lock["packages"]["node_modules/brand"] = {
            "version": "0.1.0", "license": "CC-BY-NC-4.0",
            "resolved": f"git+ssh://git@github.com/some-org/brand.git#{sha}"}
        (self.ui / "package-lock.json").write_text(json.dumps(lock))
        (self.ui / "src/lib/logo.ts").write_text("import logo from 'brand/logo.svg';\n")
        return {
            "https://registry.npmjs.org/alpha/-/alpha-1.0.0.tgz": tarball({"LICENSE": "alpha license"}),
            "https://registry.npmjs.org/beta/-/beta-2.0.0.tgz": tarball({"LICENSE": "beta license"}),
            "https://registry.npmjs.org/svelte/-/svelte-5.0.0.tgz": tarball({"LICENSE": "svelte"}),
            # GitHub names the archive's root after the repository and the commit, not `package`
            f"https://codeload.github.com/some-org/brand/tar.gz/{sha}": tarball(
                {"LICENSE": "non-commercial terms", "BRAND-USAGE.md": "may ship with software",
                 "README.md": "not a legal file", "assets/LICENSE": "nested"}, root=f"brand-{sha}"),
        }, sha

    def test_generate_reads_a_github_commit_dependency_with_its_usage_grant(self):
        tarballs, sha = self.with_a_github_dependency()
        webuilicenses.generate(self.ui, self.out, fetch=tarballs.__getitem__, workers=1)
        text = (self.out / "THIRD-PARTY-LICENSES.txt").read_text(encoding="utf-8")
        self.assertIn("brand@0.1.0 (CC-BY-NC-4.0): LICENSE\n", text)
        self.assertIn("non-commercial terms", text)
        self.assertIn("brand@0.1.0 (CC-BY-NC-4.0): BRAND-USAGE.md\n", text)
        self.assertIn("may ship with software", text)
        self.assertNotIn("not a legal file", text)
        self.assertNotIn("nested", text)
        rows = {row["package"]: row for row in webuilicenses._listed(self.out)}
        self.assertEqual(rows["brand"]["files"], "BRAND-USAGE.md;LICENSE")
        # the list keeps what the lockfile says, so the commit stays readable from it
        self.assertEqual(rows["brand"]["tarball"], f"git+ssh://git@github.com/some-org/brand.git#{sha}")
        self.assertEqual(webuilicenses.check(self.ui, self.out), [])

    def test_check_reports_a_github_dependency_the_texts_were_generated_without(self):
        self.generated()
        self.with_a_github_dependency()
        problems = webuilicenses.check(self.ui, self.out)
        self.assertEqual(len(problems), 2, problems)
        self.assertIn("package-lock.json is", problems[0])
        self.assertIn("brand@0.1.0", problems[1])

    def reuse_toml(self, expression):
        path = Path(self.temp.name) / "REUSE.toml"
        path.write_text('version = 1\n\n[[annotations]]\npath = "other.txt"\n'
                        'SPDX-License-Identifier = "0BSD"\n\n[[annotations]]\n'
                        'path = ["out/packages.csv", "out/THIRD-PARTY-LICENSES.txt"]\n'
                        f'SPDX-License-Identifier = "{expression}"\n')
        return path

    def test_the_reuse_annotation_names_every_license_of_the_list(self):
        tarballs, _ = self.with_a_github_dependency()
        webuilicenses.generate(self.ui, self.out, fetch=tarballs.__getitem__, workers=1)
        self.assertEqual(webuilicenses.check_reuse(self.out, self.reuse_toml("MIT AND ISC AND CC-BY-NC-4.0")), [])
        problems = webuilicenses.check_reuse(self.out, self.reuse_toml("MIT AND ISC"))
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("CC-BY-NC-4.0 is a license in packages.csv", problems[0])

    def test_the_reuse_annotation_names_no_license_the_list_does_not_have(self):
        tarballs, _ = self.with_a_github_dependency()
        webuilicenses.generate(self.ui, self.out, fetch=tarballs.__getitem__, workers=1)
        problems = webuilicenses.check_reuse(
            self.out, self.reuse_toml("MIT AND ISC AND CC-BY-NC-4.0 AND Unlicense"))
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("Unlicense is named by REUSE.toml's annotation", problems[0])

    def test_a_license_of_the_list_needs_its_text_in_the_licenses_folder(self):
        self.generated()
        licenses = Path(self.temp.name) / "LICENSES"
        licenses.mkdir()
        (licenses / "MIT.txt").write_text("mit")
        problems = webuilicenses.check_reuse(self.out, self.reuse_toml("MIT AND ISC"), licenses)
        self.assertEqual(problems, ["ISC is a license in packages.csv without a text in LICENSES/"])

    def test_a_text_file_without_a_reuse_annotation_is_reported(self):
        self.generated()
        path = Path(self.temp.name) / "REUSE.toml"
        path.write_text('version = 1\n\n[[annotations]]\npath = "other.txt"\nSPDX-License-Identifier = "MIT"\n')
        self.assertEqual(webuilicenses.check_reuse(self.out, path),
                         ["REUSE.toml has no annotation for THIRD-PARTY-LICENSES.txt in out"])

    def test_the_committed_texts_and_their_reuse_annotation_agree(self):
        committed = webuilicenses.REUSE_TOML.parent / "llama/legal/natives/webui-npm"
        self.assertEqual(webuilicenses.check_texts(committed), [])
        self.assertEqual(webuilicenses.check_reuse(committed), [])
        self.assertEqual(webuilicenses.check_notice(committed), [])

    def test_the_notice_row_counts_the_listed_packages(self):
        self.generated()
        listed = webuilicenses._listed(self.out)
        counts = {}
        for entry in listed:
            counts[entry["license"]] = counts.get(entry["license"], 0) + 1
        parts = ", ".join(f"{license.strip('()')} {count}" for license, count in sorted(counts.items()) if license)
        notice = Path(self.temp.name) / "NOTICE.md"
        notice.write_text(f"| WebUI npm bundle | x | y | {len(listed)} pkgs: {parts} | `webui-npm` | z |\n")
        self.assertEqual(webuilicenses.check_notice(self.out, notice), [])
        notice.write_text(f"| WebUI npm bundle | x | y | {len(listed) + 75} pkgs: {parts} | `webui-npm` | z |\n")
        problems = webuilicenses.check_notice(self.out, notice)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn(f"{len(listed)} pkgs:", problems[0])
        notice.write_text("| something else |\n")
        self.assertIn("not one", webuilicenses.check_notice(self.out, notice)[0])

    def test_a_dependency_that_is_no_fixed_archive_is_refused(self):
        for resolved in ("git+ssh://git@github.com/ggml-org/llama-brand.git#master",
                         "git+ssh://git@gitlab.com/a/b.git#" + "0" * 40,
                         "https://codeload.github.com/ggml-org/llama-brand/tar.gz/master",
                         "https://codeload.github.com/ggml-org/llama-brand/zip/" + "0" * 40,
                         "https://example.org/alpha.tgz", ""):
            with self.assertRaisesRegex(ValueError, "alpha@1.0.0"):
                webuilicenses.tarball_url({"name": "alpha", "version": "1.0.0", "resolved": resolved})

    def test_the_grant_next_to_a_license_is_a_legal_file_too(self):
        # llama-brand: CC BY-NC by its LICENSE, redistributable with software by its BRAND-USAGE.md
        self.assertTrue(webuilicenses.LEGAL.match("llama-brand-f055/BRAND-USAGE.md"))
        self.assertTrue(webuilicenses.LEGAL.match("llama-brand-f055/LICENSE"))
        self.assertFalse(webuilicenses.LEGAL.match("llama-brand-f055/README.md"))
        self.assertFalse(webuilicenses.LEGAL.match("llama-brand-f055/fonts/OFL.txt"))

    def test_a_package_under_several_licenses_brings_the_texts_of_its_parts(self):
        # llama-brand from npm (b12521): "CC-BY-NC-4.0 AND MIT AND OFL-1.1", the CSS's MIT text in
        # css/LICENSE and the fonts' OFL in fonts/OFL.txt; a package under one license keeps only
        # its root files (alpha's lib/LICENSE stays out).
        lock = json.loads((self.ui / "package-lock.json").read_text())
        lock["packages"]["node_modules/alpha"]["license"] = "CC-BY-NC-4.0 AND MIT AND OFL-1.1"
        (self.ui / "package-lock.json").write_text(json.dumps(lock))
        tarballs = {
            "https://registry.npmjs.org/alpha/-/alpha-1.0.0.tgz": tarball({
                "LICENSE": "marks license", "css/LICENSE": "css mit", "fonts/OFL.txt": "font ofl",
                "README.md": "readme", "node_modules/x/LICENSE": "vendored"}),
            "https://registry.npmjs.org/beta/-/beta-2.0.0.tgz": tarball({"LICENSE": "beta license",
                                                                         "lib/LICENSE": "beta nested"}),
            "https://registry.npmjs.org/svelte/-/svelte-5.0.0.tgz": tarball({"LICENSE": "svelte"}),
        }
        webuilicenses.generate(self.ui, self.out, fetch=tarballs.__getitem__, workers=1)
        text = (self.out / "THIRD-PARTY-LICENSES.txt").read_text(encoding="utf-8")
        for name in ("LICENSE", "css/LICENSE", "fonts/OFL.txt"):
            self.assertIn(f"alpha@1.0.0 (CC-BY-NC-4.0 AND MIT AND OFL-1.1): {name}\n", text)
        for content in ("marks license", "css mit", "font ofl"):
            self.assertIn(content, text)
        for content in ("readme", "vendored", "beta nested"):
            self.assertNotIn(content, text)
        self.assertTrue(webuilicenses.NESTED_LEGAL.match("package/fonts/OFL.txt"))
        self.assertFalse(webuilicenses.NESTED_LEGAL.match("package/LICENSE"))

    def test_declared_ids_leave_the_operators_out(self):
        self.assertEqual(webuilicenses.declared_ids("(MPL-2.0 OR Apache-2.0)"), ["MPL-2.0", "Apache-2.0"])
        self.assertEqual(webuilicenses.declared_ids(""), [])


if __name__ == "__main__":
    unittest.main()
