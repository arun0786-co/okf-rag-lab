"""Question answering: retrieve-then-read (RAG) and a link-walking agent over an OKF bundle."""
import json
import re

import httpx

from .retrieve import BM25

ANSWER = """Answer the question using the passages below.
Reply with the short answer only: a name, date, number, short phrase, or yes/no. No explanation.

{ctx}

Question: {q}
Answer:"""


def clean(a):
    a = a.strip().split("\n")[0].strip()
    a = re.sub(r"^(answer|final answer)\s*:\s*", "", a, flags=re.I)
    return a.strip().strip('"').rstrip(".")


def rag(llm, retriever, titles, corpus, q, k=5):
    """retriever=None is the closed-book baseline: no passages, the model's own knowledge."""
    hits = [titles[i] for i in retriever.search(q, k=k)] if retriever else []
    ctx = "\n\n".join(f"[{t}] {corpus[t]}" for t in hits) or "(no passages)"
    out, u = llm.chat([{"role": "user", "content": ANSWER.format(ctx=ctx, q=q)}], max_tokens=40)
    return {"pred": clean(out), "seen": hits, "in": u["in"], "out": u["out"], "calls": 1, "sec": u["sec"]}


AGENT = """You answer a question by browsing a wiki. The wiki has one page per topic.
Each turn, reply with exactly one JSON object and nothing else, one of:
{{"action": "search", "query": "<words from a page title>"}}  lists pages whose title or description match
{{"action": "open", "path": "<page path>"}}                    shows a page and the pages it links to
{{"action": "answer", "text": "<short answer>"}}               ends; a name, date, number, short phrase, or yes/no
You have at most {steps} actions. Open pages to check facts before answering.

Top of the wiki:
{root}

Question: {q}"""


class Walker:
    def __init__(self, bundle, root_index):
        self.b, self.root = bundle, root_index
        self.paths = list(bundle.concepts)
        self.search_ix = BM25([f"{c['fm'].get('title', '')} {c['fm'].get('title', '')} {c['fm'].get('description', '')}"
                               for c in bundle.concepts.values()])

    def title(self, p):
        return self.b.concepts[p]["fm"].get("title", p)

    def show(self, p, limit=2500):
        c = self.b.concepts[p]
        body = c["body"].strip()
        body = body[:limit] + (" ..." if len(body) > limit else "")
        links = "\n".join(f"- {self.title(x)} ({x})" for x in c["links"]) or "- (none)"
        return f"Page {p}: {self.title(p)}\n{body}\n\nLinks:\n{links}"

    def run(self, llm, q, steps=8):
        msgs = [{"role": "user", "content": AGENT.format(steps=steps, root=self.root, q=q)}]
        seen, tin, tout, sec, calls = [], 0, 0, 0.0, 0
        pred, overflow = "", False
        for i in range(steps + 1):
            if i == steps:
                msgs.append({"role": "user", "content": 'No actions left. Reply {"action": "answer", "text": "..."} now.'})
            try:
                out, u = llm.chat(msgs, max_tokens=120)
            except httpx.HTTPStatusError:      # conversation longer than the server's context
                overflow = True
                break
            tin, tout, sec, calls = tin + u["in"], tout + u["out"], sec + u["sec"], calls + 1
            msgs.append({"role": "assistant", "content": out})
            m = re.search(r"\{.*?\}", out, re.S)
            try:
                a = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                a = {}
            act = a.get("action")
            if act == "answer" or i == steps:
                pred = clean(str(a.get("text", out)))
                break
            if act == "search":
                hits = [self.paths[j] for j in self.search_ix.search(str(a.get("query", "")), k=6)]
                obs = "\n".join(f"- {self.title(p)} ({p}): {self.b.concepts[p]['fm'].get('description', '')}" for p in hits) or "No pages found."
            elif act == "open" and "/" + str(a.get("path")).lstrip("/") in self.b.concepts:
                p = "/" + str(a["path"]).lstrip("/")
                if p not in seen:
                    seen.append(p)
                obs = self.show(p)
            elif act == "open":
                obs = f"No page at {a.get('path')}. Use a path exactly as listed."
            else:
                obs = "Reply with one JSON object as described."
            msgs.append({"role": "user", "content": obs})
        return {"pred": pred, "seen": [self.title(p) for p in seen], "in": tin, "out": tout,
                "calls": calls, "sec": sec, "overflow": overflow, "trace": msgs[1:]}
