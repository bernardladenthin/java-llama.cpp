# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# The backend directory a build writes into: <root>/net/ladenthin/llama/<OS_NAME>/<OS_ARCH>/<backend>. The root is
# JLLAMA_NATIVES_DIR, empty by default for the source tree's src/main/natives, which the natives profile packs and
# surefire puts on the test classpath. A second build tree of the same checkout -- a counter-check build with one
# patch moved out, another configuration -- names a root of its own: on the default, its configure rewrote the main
# tree's jllama-build.txt and jllama-sbom.json (they then named its patch set) and its build the main tree's
# libraries. A relative root is taken from the build directory.

function(jllama_natives_dir out_var source_dir os_name os_arch backend)
    if(DEFINED JLLAMA_NATIVES_DIR AND NOT JLLAMA_NATIVES_DIR STREQUAL "")
        get_filename_component(root "${JLLAMA_NATIVES_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
    else()
        set(root "${source_dir}/src/main/natives")
    endif()
    set(${out_var} "${root}/net/ladenthin/llama/${os_name}/${os_arch}/${backend}" PARENT_SCOPE)
endfunction()
