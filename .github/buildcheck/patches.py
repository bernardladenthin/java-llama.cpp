# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The llama/patches/*.patch files, checked as TEXT before any job applies them: every hunk header
declares exactly the lines its body carries.

Why a check of the text, when the applier is fail-loud. `git apply` (and `git apply --check`) reads
a hunk by its header counts and then looks for the next header. Lines left over after the counted
body are not an error to it: they are skipped as the start of the next (non-existent) header. So a
new-file hunk that says `@@ -0,0 +1,25 @@` over 27 `+` lines applies "cleanly" and writes the first
25 lines -- the file is truncated, silently. That is what #489 shipped (two comment lines added to
`prefetch.h` inside patch 0017 without touching the count): `prefetch.h` ended in the middle of its
one function, every translation unit including it failed, and run 37922404867 went red in 24 jobs
before #492 corrected the count. Checking that a patch applies is not checking that it applies
correctly; this module checks the half `git apply --check` cannot, in the `code-style` job, in the
first minutes of every run and with no llama.cpp source needed.

Two shapes are reported, for every hunk of every patch:
  * the body ends before the header's counts are satisfied -- a header that claims too much, or a
    patch cut short; `git apply` rejects this one as corrupt, so it is caught here earlier, not only;
  * lines that look like body (`+`, `-` or context) follow a satisfied hunk before the next header --
    the #489 shape, which `git apply` accepts and truncates.
The patch header text before the first `diff --git` is free prose and is not inspected.
"""

import glob
import os
import re

PATCH_DIR = os.path.join("llama", "patches")
DOC = os.path.join("docs", "patches.md")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
# What may follow a complete hunk: the next hunk, the next file's header, or the format-patch
# signature trailer (`-- ` alone or followed by the git version).
HEADER_PREFIXES = ("diff --git ", "index ", "--- ", "+++ ", "new file mode ", "deleted file mode ", "old mode ",
                   "new mode ", "similarity index ", "dissimilarity index ", "rename from ", "rename to ",
                   "copy from ", "copy to ", "Binary files ")
TRAILER = re.compile(r"^-- (\d|$)")


def _is_header(line):
    return bool(HUNK.match(line)) or line.startswith(HEADER_PREFIXES) or bool(TRAILER.match(line))


def audit(text, name="<patch>"):
    """(problems, hunks) of one patch's text: the problems as messages naming the patch, the line and
    the file the hunk belongs to, and the number of hunks seen."""
    problems = []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    hunks = 0
    target = "?"
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("+++ "):
            target = line[4:].strip()
            target = target[2:] if target.startswith("b/") else target
        match = HUNK.match(line)
        if not match:
            i += 1
            continue
        hunks += 1
        header_line = i + 1
        old = int(match.group(2)) if match.group(2) is not None else 1
        new = int(match.group(4)) if match.group(4) is not None else 1
        o = n = 0
        i += 1
        while i < len(lines) and (o < old or n < new):
            body = lines[i]
            if body.startswith("\\"):  # "\ No newline at end of file" belongs to the line before it
                i += 1
                continue
            if body.startswith("+"):
                n += 1
            elif body.startswith("-"):
                o += 1
            elif body.startswith(" ") or body == "":
                o += 1
                n += 1
            else:
                break
            i += 1
        if o != old or n != new:
            problems.append(f"{name}:{header_line}: the hunk for {target} declares -{old},+{new} lines but its body "
                            f"ends after -{o},+{n} -- a header claiming too much or a patch cut short; `git apply` "
                            f"rejects it as corrupt")
            continue
        extra = 0
        while i < len(lines) and not _is_header(lines[i]):
            body = lines[i]
            if body.startswith(("+", "-", " ")):
                extra += 1
            elif body != "" and not body.startswith("\\"):
                break
            i += 1
        if extra:
            problems.append(f"{name}:{header_line}: {extra} line(s) after the hunk for {target} are not covered by "
                            f"its header (-{old},+{new}) -- `git apply` drops them silently and writes a truncated "
                            f"file; recount the header")
    return problems, hunks


def check(root, patch_dir=PATCH_DIR):
    """(problems, patches, hunks) over every *.patch of the directory, in name order."""
    problems = []
    paths = sorted(glob.glob(os.path.join(root, patch_dir, "*.patch")))
    hunks = 0
    for path in paths:
        with open(path, "rb") as f:
            text = f.read().decode("utf-8", errors="surrogateescape")
        found, count = audit(text, os.path.relpath(path, root).replace(os.sep, "/"))
        problems += found
        hunks += count
    return problems, len(paths), hunks


# --- the rendered page -----------------------------------------------------------------------------
#
# docs/patches.md is generated from the patch files, never written by hand: a consumer who asks
# "what does a java-llama.cpp binary carry that upstream b<nnnn> does not" gets one short page that
# cannot drift from the patches, because `code-style` fails when the committed page differs from what
# `check-patches.py --render` writes. jllama-build.txt in every natives directory names the same patch
# ids, so the page and the artefact describe the same set.
#
# The page reads three things of a patch's header (the prose before the first `diff --git`):
#   * its first line, `<area>: <what the patch does>`: the description, and the table it goes into;
#   * a line `Upstream issue: #<n>` (or `Upstream PR:`, several numbers allowed): llama.cpp's own report
#     of what the patch fixes, or the pull request it carries;
#   * every other `#<n>` of llama.cpp: a change the header refers to.

DOC_HEAD = """<!--
SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>

SPDX-License-Identifier: MIT
-->

# Patches carried on top of llama.cpp

<!-- GENERATED by `python3 .github/check-patches.py --render` from llama/patches/*.patch -- do not edit;
     the code-style job fails when this page is stale. -->

Every native library this project ships is built from the pinned llama.cpp source with the patches
below applied, in the order of their ids. They are the difference between a java-llama.cpp binary and
upstream's: fixes llama.cpp does not have yet, and what a host that embeds llama.cpp in its own
process -- here the JVM -- needs from it. A patch is dropped as soon as llama.cpp carries the fix.

- **Patch** links to the patch file. Its header says what goes wrong without the patch, which test holds
  it and when it can be dropped.
- **Upstream** links to llama.cpp's own issue about the same problem, or to the pull request the patch
  carries. Empty: none is known.
- **Refers to** links to the changes in llama.cpp the header mentions, for example the one that
  introduced the problem.

Every natives jar names the ids it was built with in its `jllama-build.txt` (`patches=`), and a hash
over the set (`patches.sha256=`).
"""

LLAMA_CPP = "ggml-org/llama.cpp"
# The tables of the page: their heading and the areas (the title's prefix) each holds.
AREAS = (
    ("Server", ("server",)),
    ("Common (arguments, sampling, chat templates, logging)", ("common",)),
    ("llama (models, contexts, quantizer, fine-tuning)", ("llama",)),
    ("ggml (tensors and backends)", ("ggml",)),
    ("mtmd (images, audio, video)", ("mtmd",)),
    ("Vendored libraries", ("vendor", "cpp")),
)
OTHER_AREA = "Other"
# The title's prefix without what follows its first word: ggml of "ggml-cpu(amx): ".
AREA = re.compile(r"^([a-z][\w.]*)[\w.-]*(?:\([^)]*\))?\s*:\s")
UPSTREAM_LINE = re.compile(r"^Upstream (?:issue|PR)s?:(.*)$", re.MULTILINE)
# A bare number is llama.cpp's when it has four or five digits: this project's own have three.
REFERENCE = re.compile(r"(?<![\w/#])(?:([\w.-]+/[\w.-]+)#(\d+)|#(\d{4,5}))\b")


def references(text):
    """llama.cpp's issue and pull request numbers a text names, ascending, each once."""
    found = set()
    for repo, number, bare in REFERENCE.findall(text):
        if bare or repo == LLAMA_CPP:
            found.add(int(bare or number))
    return sorted(found)


def describe(text, name):
    """{name, id, title, area, files, hunks, upstream, related} of one patch's text (see above)."""
    prose = re.split(r"^diff --git ", text, maxsplit=1, flags=re.MULTILINE)[0].strip()
    files = []
    for target in re.findall(r"^\+\+\+ (.+?)\s*$", text, re.MULTILINE):
        target = target[2:] if target.startswith("b/") else target
        if target != "/dev/null" and target not in files:
            files.append(target)
    title = re.sub(r"^(\S+) : ", r"\1: ", prose.split("\n")[0].strip()) or name
    patch_id = re.match(r"^(\d+)", name)
    area = AREA.match(title)
    prefix = area.group(1) if area else ""
    upstream = references("\n".join(UPSTREAM_LINE.findall(prose)))
    return {"name": name, "id": patch_id.group(1) if patch_id else name, "title": title,
            "area": next((heading for heading, areas in AREAS if prefix in areas), OTHER_AREA),
            "files": files, "hunks": audit(text, name)[1], "upstream": upstream,
            "related": [n for n in references(prose) if n not in upstream]}


def _links(numbers):
    """llama.cpp's numbers as links; GitHub redirects an issue's address to the pull request of that number."""
    return " ".join(f"[#{n}](https://github.com/{LLAMA_CPP}/issues/{n})" for n in numbers)


def render(root, patch_dir=PATCH_DIR):
    """The Markdown of docs/patches.md for the patches of the repository: a table per area, in name order."""
    entries = []
    for path in sorted(glob.glob(os.path.join(root, patch_dir, "*.patch"))):
        with open(path, "rb") as f:
            entries.append(describe(f.read().decode("utf-8", errors="replace"), os.path.basename(path)))
    link = os.path.relpath(patch_dir, os.path.dirname(DOC)).replace(os.sep, "/")
    out = [DOC_HEAD, f"**{len(entries)} patches.**\n"]
    for heading in [heading for heading, _ in AREAS] + [OTHER_AREA]:
        rows = [e for e in entries if e["area"] == heading]
        if not rows:
            continue
        out += [f"## {heading}", "", "| Patch | What it does | Upstream | Refers to |", "|---|---|---|---|"]
        for e in rows:
            title = e["title"].replace("|", "\\|")
            out.append(f"| [{e['id']}]({link}/{e['name']}) | {title} | {_links(e['upstream'])} | "
                       f"{_links(e['related'])} |")
        out.append("")
    return "\n".join(out)


def doc_is_current(root, patch_dir=PATCH_DIR, doc=DOC):
    """(current, path): whether the committed page equals what render() produces."""
    path = os.path.join(root, doc)
    try:
        with open(path, "rb") as f:
            committed = f.read().decode("utf-8", errors="replace")
    except OSError:
        return False, path
    return committed == render(root, patch_dir), path
