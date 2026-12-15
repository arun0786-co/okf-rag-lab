"""OpenAI-compatible chat client with a disk cache.

Works with ollama (local), llama.cpp's llama-server and vLLM. OKF_LLM_URL may
list several servers separated by commas; calls go to them in turn. Every call
is cached by a hash of (model, messages, max_tokens), so a rerun of an
experiment costs nothing and gives the same text. Safe to call from threads.
"""
import itertools
import threading
import hashlib
import json
import os
import sqlite3
import time

import httpx

BASE_URL = os.environ.get("OKF_LLM_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("OKF_LLM_MODEL", "qwen3.5:4b")
CACHE = os.environ.get("OKF_LLM_CACHE", os.path.join(os.path.dirname(__file__), "..", "cache", "llm.sqlite"))


class LLM:
    def __init__(self, model=MODEL, base_url=BASE_URL, cache=CACHE):
        self.model, self.base_url = model, base_url
        self.urls = itertools.cycle(base_url.split(","))
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        self.db = sqlite3.connect(cache, check_same_thread=False)
        self.db.execute("create table if not exists c (k text primary key, v text)")
        self.http = httpx.Client(timeout=600)

    def chat(self, messages, max_tokens=512):
        """Return (text, usage dict). temperature 0, thinking off."""
        key = hashlib.sha256(json.dumps([self.model, messages, max_tokens]).encode()).hexdigest()
        with self.lock:
            row = self.db.execute("select v from c where k=?", (key,)).fetchone()
            url = next(self.urls)
        if row:
            v = json.loads(row[0])
            return v["text"], v["usage"]
        body = {
            "model": self.model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": "none",                 # ollama
            "chat_template_kwargs": {"enable_thinking": False},         # vLLM
        }
        t0 = time.time()
        r = self.http.post(f"{url}/chat/completions", json=body)
        r.raise_for_status()
        j = r.json()
        text = j["choices"][0]["message"]["content"] or ""
        u = j.get("usage", {})
        usage = {"in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0),
                 "sec": round(time.time() - t0, 3)}
        with self.lock:
            self.db.execute("insert or replace into c values (?,?)",
                            (key, json.dumps({"text": text, "usage": usage})))
            self.db.commit()
        return text, usage
