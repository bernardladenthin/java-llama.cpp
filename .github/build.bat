REM SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
REM
REM SPDX-License-Identifier: MIT OR Apache-2.0

@echo off
setlocal enabledelayedexpansion

REM The core project (CMakeLists.txt + src\) lives in the `llama\` module of the Maven
REM reactor. Re-root here once (relative to this script's own location) so cmake
REM configures the module regardless of the caller's CWD.
cd /d "%~dp0..\llama" || exit /b 1

REM ---------------------------------------------------------------------------
REM Optional shared compiler cache: sccache fronting Depot Cache (WebDAV).
REM Mirrors build.sh's sccache_can_wrap_compiler() probe. Because sccache *is*
REM the compiler launcher (cmake runs `sccache cl.exe ...` for every TU), a
REM present-but-crashing sccache would red every build; so we trust it only after
REM a trivial TU compiles *through* it. Enabled only when USE_CACHE=true AND
REM sccache is on PATH AND the probe succeeds; otherwise the build proceeds
REM uncached and green. The Visual Studio generator jobs do NOT set USE_CACHE, so
REM this stays inert for them (and the VS generator ignores
REM CMAKE_{C,CXX}_COMPILER_LAUNCHER anyway -- only Ninja/Makefiles honor it).
REM SCCACHE_IDLE_TIMEOUT=0 (unless the job sets it): the server the probe starts lives
REM until the job ends. With sccache's default of 600 s it stopped during the long
REM stretches of a build and a new one counted only what came after, so the stats
REM table below showed a fraction of the requests (the Windows ROCm job: 67 of ~160).
REM ---------------------------------------------------------------------------
set "LAUNCH="
if /I "%USE_CACHE%"=="true" (
    if not defined SCCACHE_IDLE_TIMEOUT set "SCCACHE_IDLE_TIMEOUT=0"
    where sccache >nul 2>&1
    if errorlevel 1 (
        echo build.bat: USE_CACHE=true but sccache not on PATH; building WITHOUT cache.
    ) else (
        set "PROBE_DIR=%TEMP%\sccache-probe-%RANDOM%"
        mkdir "!PROBE_DIR!" >nul 2>&1
        (echo int sccache_probe_verify = 0;)> "!PROBE_DIR!\probe.c"
        sccache cl.exe /nologo /c "!PROBE_DIR!\probe.c" /Fo"!PROBE_DIR!\probe.obj" > "!PROBE_DIR!\probe.log" 2>&1
        if errorlevel 1 (
            echo build.bat: sccache probe FAILED wrapping cl.exe -- building WITHOUT cache.
            type "!PROBE_DIR!\probe.log"
        ) else (
            echo build.bat: sccache probe OK ^(wrapped cl.exe^).
            set "LAUNCH=-DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache"
        )
        rmdir /s /q "!PROBE_DIR!" >nul 2>&1
    )
)

REM nvcc goes through sccache too in a CUDA build (since 2026-12-08), as in build.sh:
REM the per-arch .cu device passes are nearly all of the Windows CUDA job (96 min uncached
REM in run 40217818548). sccache once failed every .cu compile here (`sccache: error:
REM Could not parse shell line`, mozilla/sccache#2470, fixed by #2811 in 0.18.0; the
REM pinned version is 0.20.0); should a .cu compile fail through it again, the retry
REM below builds once more without any launcher. SCCACHE_WRAP_NVCC=false opts out.
set "WRAP_NVCC="
if defined LAUNCH if /I not "%SCCACHE_WRAP_NVCC%"=="false" echo %* | findstr /I /C:"-DGGML_CUDA=ON" >nul && set "WRAP_NVCC=1"
if defined WRAP_NVCC set "LAUNCH=!LAUNCH! -DCMAKE_CUDA_COMPILER_LAUNCHER=sccache"
if defined WRAP_NVCC echo build.bat: sccache will also wrap nvcc ^(CUDA build; SCCACHE_WRAP_NVCC=false opts out^).

REM The probe above only proves sccache can wrap cl.exe. Several jobs compile with a
REM different compiler (clang-cl on arm64, ROCm's clang, Intel icx), which sccache may
REM refuse or mishandle -- so a configure or build that fails WITH the launcher is
REM retried ONCE from a clean build dir WITHOUT it (the build.sh retry, but unconditional:
REM cmd cannot tee the output to match an sccache error signature). A genuine compile
REM error therefore still fails, just after one uncached attempt; a cache/compiler
REM incompatibility ends green and uncached, never red.
REM -DGGML_CCACHE=OFF on every configure: ggml otherwise self-enables any ccache/sccache it
REM finds on PATH when no launcher is set -- i.e. exactly in the probe-failed and retry
REM cases -- via the global RULE_LAUNCH_COMPILE, silently re-caching the uncached build.
REM No goto/labels on purpose: cmd's label search is unreliable in a script with LF line
REM endings. .gitattributes checks this file out with CRLF, but a copy made without git may not.
set "RETRY="
mkdir build
REM Under GitHub Actions llama.cpp is fetched by commit only (JLLAMA_REQUIRE_COMMIT refuses the
REM moving tag name); the retry below passes it too.
set "REQUIRE_COMMIT="
if defined GITHUB_ACTIONS set "REQUIRE_COMMIT=-DJLLAMA_REQUIRE_COMMIT=ON"
cmake -Bbuild %LAUNCH% -DGGML_CCACHE=OFF %REQUIRE_COMMIT% %*
if errorlevel 1 (
    if not defined LAUNCH exit /b 1
    set "RETRY=1"
) else (
    cmake --build build --config Release
    set "BUILD_RC=!ERRORLEVEL!"
    if not "!BUILD_RC!"=="0" if defined LAUNCH set "RETRY=1"
)
if defined RETRY (
    echo build.bat: build WITH sccache failed -- retrying ONCE from scratch WITHOUT the cache.
    sccache --show-stats
    set "LAUNCH="
    rmdir /s /q build
    mkdir build
    cmake -Bbuild -DGGML_CCACHE=OFF %REQUIRE_COMMIT% %*
    if errorlevel 1 exit /b 1
    cmake --build build --config Release
    set "BUILD_RC=!ERRORLEVEL!"
)

REM Print cache stats (best-effort) regardless of build outcome -- only when sccache
REM was wired in as the launcher.
if defined LAUNCH (
    echo build.bat: sccache --show-stats
    sccache --show-stats
    REM KISS per-job cache summary in the GitHub Actions job summary (like upstream llama.cpp's
    REM ccache-action table). Parse the text stats: the top-level "Compile requests" line is the
    REM total and the top-level "Cache hits" line is the hits (the per-language "Cache hits (C/C++)"
    REM line has "(" after the label, so the digit-anchored findstr regex skips it). Only in CI
    REM (GITHUB_STEP_SUMMARY set); local runs are untouched. Best-effort -- skipped if the two
    REM numbers can't be parsed or there were no requests. Integer math with rounding to one decimal.
    if defined GITHUB_STEP_SUMMARY (
        set "SCC_REQ="
        set "SCC_HITS="
        for /f "tokens=3" %%a in ('sccache --show-stats 2^>nul ^| findstr /r /c:"^Compile requests  *[0-9]"') do set "SCC_REQ=%%a"
        for /f "tokens=3" %%a in ('sccache --show-stats 2^>nul ^| findstr /r /c:"^Cache hits  *[0-9]"') do set "SCC_HITS=%%a"
        if defined SCC_REQ if defined SCC_HITS if !SCC_REQ! gtr 0 (
            set /a SCC_RATE10=^(!SCC_HITS! * 1000 + !SCC_REQ! / 2^) / !SCC_REQ!
            set /a SCC_WHOLE=!SCC_RATE10! / 10
            set /a SCC_DEC=!SCC_RATE10! %% 10
            >>"%GITHUB_STEP_SUMMARY%" echo ### sccache statistics
            >>"%GITHUB_STEP_SUMMARY%" echo.
            >>"%GITHUB_STEP_SUMMARY%" echo ^| Cache hits ^| Requests ^| Hit rate ^|
            >>"%GITHUB_STEP_SUMMARY%" echo ^|------------^|----------^|----------^|
            >>"%GITHUB_STEP_SUMMARY%" echo ^| !SCC_HITS! ^| !SCC_REQ! ^| !SCC_WHOLE!.!SCC_DEC!%% ^|
        )
    )
)

REM Propagate a build failure as a non-zero exit (a prior bug let a failed `cmake
REM --build` reach here and exit 0, masquerading as a green build with no artifacts).
if not "!BUILD_RC!"=="0" (
    echo build.bat: cmake --build failed with exit code !BUILD_RC!.
    exit /b !BUILD_RC!
)

REM The plain-C test of a modular build (ctest `c_abi`, see build.sh for what it proves); a no-op
REM for every build that registers no such test (--no-tests=ignore). A library jar (modular and not
REM module-only) must have registered it: there a lost registration fails the job.
set "C_ABI_NO_TESTS=ignore"
echo %* | findstr /C:"-DJLLAMA_BACKEND_DL=ON" >nul
if not errorlevel 1 (
    echo %* | findstr /C:"-DJLLAMA_MODULE_ONLY=ON" /C:"-DJLLAMA_C_ABI_TEST=OFF" >nul
    if errorlevel 1 set "C_ABI_NO_TESTS=error"
)
set "RUN_C_ABI="
if exist build\CTestTestfile.cmake set "RUN_C_ABI=1"
if "!C_ABI_NO_TESTS!"=="error" set "RUN_C_ABI=1"
if defined RUN_C_ABI (
    ctest --test-dir build -C Release --no-tests=!C_ABI_NO_TESTS! -R "^c_abi(_implicit)?$" --output-on-failure -V
    if errorlevel 1 (
        echo build.bat: the c_abi test failed or was not registered.
        exit /b 1
    )
)
