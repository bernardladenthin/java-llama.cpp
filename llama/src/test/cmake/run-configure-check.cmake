# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT
#
# Runs one configure-time check of llama/cmake/ on a tree, as the configure does:
#   cmake -DCHECK=<check file> -DFUNC=<function> -DROOT=<tree> -P run-configure-check.cmake
# A FATAL_ERROR of the check is this script's failure (exit code 1, the message on stderr).

include("${CHECK}")
cmake_language(CALL "${FUNC}" "${ROOT}")
