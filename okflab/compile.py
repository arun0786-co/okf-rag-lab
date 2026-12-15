"""Compile a corpus {title: text} into an OKF bundle.

Three modes:
  plain   no LLM. One concept per document; the body is the source text with the
          first exact mention of another title turned into a link.
  llm     an LLM gives each document a type, a one-line description and a list
          of facts that reference other concepts as [Title]; references to known
          titles become links. The body has only the facts (the "LLM wiki").
  llm+src as llm, with the source text kept under "# Source text".
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
import re
import shutil

from . import okf
from .retrieve import BM25

TYPES = ["person", "place", "film", "music", "work", "organization", "event", "other"]

PROMPT = """You are writing one page of a wiki from a source paragraph.

Source title: {title}
Source paragraph:
{text}

Other pages in the wiki that may be related:
{cands}

Reply with JSON only, in this form:
{{"type": "<one of: {types}>",
  "description": "<one sentence saying what {title} is>",
  "facts": ["<one fact from the paragraph>", ...]}}

Rules: every fact must come from the paragraph; keep names, dates and numbers
exact; include all facts in the paragraph; when a fact involves one of the
listed pages, write that page's title in square brackets exactly as listed,
for example [{example}]."""


def mentions(text, titles, me):
    """Titles (other than `me`) that occur verbatim in text, longest first."""
    low = text.lower()
    return [t for t in sorted(titles, key=len, reverse=True) if t != me and len(t) > 3 and t.lower() in low]


def link_first(text, targets):
    """Replace the first verbatim mention of each title with a Markdown link."""
    for t, path in targets:
        i = text.lower().find(t.lower())
        if i >= 0 and "](" not in text[max(0, i - 2):i]:
            text = text[:i] + f"[{text[i:i + len(t)]}]({okf.quote(path)})" + text[i + len(t):]
    return text


def ask(llm, title, text, cands):
    msg = PROMPT.format(title=title, text=text, types=", ".join(TYPES),
                        cands="\n".join(f"- {c}" for c in cands) or "- (none)",
                        example=cands[0] if cands else "Some Page")
    out, usage = llm.chat([{"role": "user", "content": msg}], max_tokens=700)
    m = re.search(r"\{.*\}", out, re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    typ = str(j.get("type", "other")).lower()
    facts = [str(f) for f in j.get("facts", []) if str(f).strip()] if isinstance(j.get("facts"), list) else []
    return {"type": typ if typ in TYPES else "other", "description": str(j.get("description", "")).strip(),
            "facts": facts, "ok": bool(facts)}, usage


def build(corpus, out, mode="plain", llm=None, ncand=8, name="hotpot", lead=None, workers=1):
    """Write the bundle to `out`. Returns stats (LLM tokens, failed parses, links).

    lead: optional {title: first sentence}, used as the description in plain mode
    and when an LLM reply cannot be parsed."""
    if os.path.exists(out):
        shutil.rmtree(out)
    titles = list(corpus)
    stats = {"in": 0, "out": 0, "sec": 0.0, "failed": 0, "links": 0, "pages": len(titles)}
    info = {}
    lead = lead or {t: re.split(r"(?<=[.!?])\s", corpus[t], maxsplit=1)[0] for t in titles}
    if mode == "plain":
        for t in titles:
            info[t] = {"type": "article", "description": lead[t], "facts": None}
    else:
        bm = BM25(titles)
        allc = {}
        for t in titles:
            cands = mentions(corpus[t], titles, t)
            for i in bm.search(corpus[t], k=ncand * 2):
                if titles[i] != t and titles[i] not in cands:
                    cands.append(titles[i])
            allc[t] = cands[:ncand]
        with ThreadPoolExecutor(workers) as ex:
            replies = list(ex.map(lambda t: ask(llm, t, corpus[t], allc[t]), titles))
        for t, (r, u) in zip(titles, replies):
            for k in ("in", "out", "sec"):
                stats[k] += u[k]
            if not r["ok"]:
                stats["failed"] += 1
                r = {"type": "other", "description": lead[t], "facts": [corpus[t]]}
            r["cands"] = allc[t]
            info[t] = r
    used, path = set(), {}
    for t in titles:
        p = f"/{info[t]['type']}/{okf.slug(t)}.md"
        i = 2
        while p in used:
            p = f"/{info[t]['type']}/{okf.slug(t)}-{i}.md"
            i += 1
        used.add(p)
        path[t] = p
    for t in titles:
        r = info[t]
        fm = {"type": r["type"], "title": t, "description": r["description"],
              "sources": [{"id": "wiki", "title": f"HotpotQA paragraph: {t}",
                           "resource": "https://en.wikipedia.org/wiki/" + okf.quote(t.replace(" ", "_"))}]}
        if mode != "plain":
            fm["generated"] = {"by": f"okflab/{llm.model}"}
        if mode == "plain":
            body = link_first(corpus[t], [(m, path[m]) for m in mentions(corpus[t], titles, t)])
        else:
            def sub(m):
                name = m.group(1)
                return f"[{name}]({okf.quote(path[name])})" if name in path and name != t else name
            facts = [re.sub(r"\[([^\]]+)\](?!\()", sub, f) for f in r["facts"]]
            body = "# Facts\n\n" + "\n".join(f"- {f}" for f in facts) + "\n"
            if mode == "llm+src":
                body += "\n# Source text\n\n" + corpus[t] + "\n"
        stats["links"] += body.count("](/")
        dst = os.path.join(out, path[t].lstrip("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "w", encoding="utf-8").write(okf.dump(fm, body))
    okf.write_index(out, f"{name} wiki ({mode})", f"Concepts compiled from {len(titles)} HotpotQA paragraphs.")
    return stats, path
