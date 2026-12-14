"""Read, write and check OKF v0.3 bundles (the subset this project uses).

Spec: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
A bundle is a directory of Markdown files with YAML frontmatter. A concept is a
.md file, not named index.md or log.md, whose frontmatter has a non-empty
`type`. Links are ordinary Markdown links, either bundle-relative (/a/b.md) or
relative to the file (./b.md, ../a/b.md).
"""
import os
import posixpath
import re
from urllib.parse import quote, unquote

import yaml

RESERVED = {"index.md", "log.md"}
LINK = re.compile(r"(?<!!)\[([^\]]*)\]\(([^)\s]+)\)")


def slug(s):
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:80] or "x"
    return s + "-page" if s + ".md" in RESERVED else s


def dump(fm, body):
    return "---\n" + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True) + "---\n\n" + body.rstrip() + "\n"


def parse(text):
    """Return (frontmatter dict or None, body). Follows spec section 4."""
    lines = text.split("\n")
    if not lines or lines[0] != "---":
        return None, text
    for i in range(1, len(lines)):
        if lines[i] == "---":
            fm = yaml.safe_load("\n".join(lines[1:i])) or {}
            if not isinstance(fm, dict):
                raise ValueError("frontmatter is not a mapping")
            return fm, "\n".join(lines[i + 1:])
    raise ValueError("frontmatter not closed")


def resolve(src, target):
    """Bundle path of a link target written in file `src`, or None if external."""
    target = target.split("#")[0]
    if not target or re.match(r"^[a-z][a-z0-9+.-]*:", target):
        return None
    target = unquote(target)
    if target.startswith("/"):
        p = target.lstrip("/")
    else:
        p = posixpath.join(posixpath.dirname(src).lstrip("/"), target)
    p = posixpath.normpath(p)
    if p == ".." or p.startswith("../"):
        return None
    return "/" + p


class Bundle:
    """In-memory view of a bundle: concepts by path, with outgoing concept links."""

    def __init__(self, root):
        self.root, self.concepts, self.warnings = root, {}, []
        for d, dirs, files in os.walk(root):
            dirs[:] = sorted(x for x in dirs if not x.startswith("."))
            for f in sorted(files):
                if f.startswith(".") or not f.endswith(".md") or f in RESERVED:
                    continue
                path = "/" + os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/")
                fm, body = parse(open(os.path.join(d, f), encoding="utf-8").read())
                if not fm or not fm.get("type"):
                    self.warnings.append(f"{path}: no type, not a concept")
                    continue
                self.concepts[path] = {"fm": fm, "body": body}
        for path, c in self.concepts.items():
            outs = []
            for _, t in LINK.findall(c["body"]):
                p = resolve(path, t)
                if p in self.concepts and p != path and p not in outs:
                    outs.append(p)
            c["links"] = outs

    def text(self, path):
        return open(os.path.join(self.root, path.lstrip("/")), encoding="utf-8").read()


def write_index(root, title, description):
    """Root index.md with bundle metadata, plus one index.md per subdirectory."""
    for d, dirs, files in os.walk(root):
        dirs.sort()
        rel = os.path.relpath(d, root)
        entries = []
        for f in sorted(files):
            if f in RESERVED or not f.endswith(".md"):
                continue
            fm, _ = parse(open(os.path.join(d, f), encoding="utf-8").read())
            if fm and fm.get("type"):
                entries.append(f"* [{fm.get('title', f[:-3])}]({quote(f)}) - {fm.get('description', '')}".rstrip(" -"))
        subs = [f"* [{x}]({x}/) - {len(os.listdir(os.path.join(d, x))) - 1} concepts" for x in dirs]
        body = ""
        if subs:
            body += "# Sections\n\n" + "\n".join(subs) + "\n\n"
        if entries:
            body += "# Concepts\n\n" + "\n".join(entries) + "\n"
        if rel == ".":
            text = dump({"okf_version": "0.3", "title": title, "description": description}, body)
        else:
            text = body
        open(os.path.join(d, "index.md"), "w", encoding="utf-8").write(text)


def check(root):
    """Conformance per spec section 11.1. Returns a list of errors (empty = conformant)."""
    errs = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        for f in files:
            if not f.endswith(".md") or f.startswith("."):
                continue
            p = os.path.join(d, f)
            try:
                fm, _ = parse(open(p, encoding="utf-8").read())
            except Exception as e:  # noqa: BLE001
                errs.append(f"{p}: {e}")
                continue
            if f == "log.md" and fm is not None:
                errs.append(f"{p}: log.md must not have frontmatter")
            if f == "index.md" and fm is not None and os.path.abspath(d) != os.path.abspath(root):
                errs.append(f"{p}: only the root index.md may have frontmatter")
    return errs
