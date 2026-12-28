"""Tiny HTTP clients for the Metaculus API and OpenRouter (stdlib only)."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

METACULUS = "https://www.metaculus.com/api"
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_KEY = "https://openrouter.ai/api/v1/key"
UA = "niminimion-forecast-bot/0.1 (+https://www.metaculus.com/futureeval/)"


def _read(r, deadline):
    """Read a response with a wall-clock limit: the socket timeout alone never fires
    while a server keeps sending keep-alive bytes."""
    parts = []
    while True:
        if time.monotonic() > deadline:
            raise TimeoutError("response took too long")
        part = r.read1(65536)
        if not part:
            return b"".join(parts)
        parts.append(part)


def _request(url, *, method="GET", headers=None, body=None, timeout=300, retries=4):
    data = json.dumps(body).encode() if body is not None else None
    h = {"User-Agent": UA, "Accept": "application/json"}
    if data is not None:
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = _read(r, time.monotonic() + timeout)
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:1500]
            msg = re.sub(r"user_[A-Za-z0-9]{8,}", "user_***", msg)  # Actions logs are public
            last = RuntimeError(f"{method} {url} -> {e.code}: {msg}")
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(5 * 2 ** attempt)
                continue
            raise last
        except (urllib.error.URLError, TimeoutError) as e:
            slow = isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)
            # A slow answer is not retried by chat(): the caller moves on to the next model.
            last = RuntimeError(f"{method} {url} -> " + (f"no full answer within {timeout}s" if slow
                                                         else f"upstream network error: {e}"))
            time.sleep(5 * 2 ** attempt)
    raise last


class Metaculus:
    def __init__(self, token: str):
        self.h = {"Authorization": f"Token {token}"}

    def open_posts(self, tournament, limit=100):
        q = urllib.parse.urlencode({
            "limit": limit, "offset": 0, "order_by": "-hotness",
            "forecast_type": "binary,multiple_choice,numeric,discrete",
            "tournaments": tournament, "statuses": "open",
            "include_description": "true",
        })
        return _request(f"{METACULUS}/posts/?{q}", headers=self.h).get("results", [])

    def post(self, post_id):
        return _request(f"{METACULUS}/posts/{post_id}/", headers=self.h)

    def forecast(self, question_id, payload):
        return _request(f"{METACULUS}/questions/forecast/", method="POST", headers=self.h,
                        body=[{"question": question_id, "source": "api", **payload}])

    def comment(self, post_id, text):
        return _request(f"{METACULUS}/comments/create/", method="POST", headers=self.h,
                        body={"text": text, "parent": None, "included_forecast": True,
                              "is_private": True, "on_post": post_id})


class AskNews:
    """Live news search (GET /v1/news/search, 1 credit per call within 48 h)."""
    BASE = "https://api.asknews.app/v1/news/search"

    def __init__(self, api_key: str):
        self.key = api_key
        self.scheme = "Bearer "

    def latest(self, query, n=8, hours_back=48):
        q = urllib.parse.urlencode({
            "query": query[:400], "n_articles": n, "hours_back": hours_back,
            "time_filter": "pub_date", "method": "nl", "return_type": "string",
        })
        try:
            r = _request(f"{self.BASE}?{q}", headers={"Authorization": self.scheme + self.key},
                         timeout=60, retries=2)
        except RuntimeError as e:
            if " 401" in str(e) and self.scheme:
                self.scheme = ""  # some deployments expect the raw key
                return self.latest(query, n, hours_back)
            raise
        return r.get("as_string") or ""


class OpenRouter:
    def __init__(self, key: str):
        self.h = {"Authorization": f"Bearer {key}"}
        self.cost = 0.0
        self.calls = 0
        self.answered_by = {}   # which models really answered the agent's turns
        self.exhausted = False  # set when further calls are pointless this run
        self.fallbacks = []     # free mode: models OpenRouter may switch to when one is busy
        self.retries = 4
        self.max_tokens = 6000
        self.busy = 0           # consecutive "provider overloaded" failures
        self.timeout = 180      # wall-clock seconds for one model answer
        self.reasoning = None   # e.g. {"effort": "low"}
        self.busy_wait = 40     # seconds before the single retry when every model is busy

    def key_info(self):
        """GET /api/v1/key -> {"is_free_tier": bool, "limit": ..., ...} ({} on failure)."""
        try:
            return _request(OPENROUTER_KEY, headers=self.h, timeout=30, retries=2).get("data") or {}
        except Exception as e:  # noqa: BLE001 - detection must never crash the run
            print(f"  ! could not read OpenRouter key info: {e}")
            return {}

    def chat(self, model, prompt, temperature=0.7, max_tokens=None):
        body = {"model": model, "temperature": temperature,
                "max_tokens": max_tokens or self.max_tokens,
                "messages": [{"role": "user", "content": prompt}],
                "usage": {"include": True}}
        if self.reasoning:
            body["reasoning"] = self.reasoning
        if self.fallbacks:
            # https://openrouter.ai/docs/guides/routing/model-fallbacks (3 models at most)
            chain = [model] + [m for m in self.fallbacks if m != model]
            try:
                return self._send({**body, "models": chain[:3]})
            except RuntimeError as e:
                if self.exhausted or "upstream" not in str(e):
                    raise
            time.sleep(self.busy_wait)
            rest = chain[3:] + chain[:3]  # models not tried yet go first
            return self._send({**body, "model": rest[0], "models": rest[:3]})
        return self._send(body)

    def turn(self, model, messages, tools=None):
        """One agent turn: returns the assistant message, which may contain tool calls."""
        body = {"model": model, "temperature": 0.5, "max_tokens": self.max_tokens,
                "messages": messages, "usage": {"include": True}}
        if self.reasoning:
            body["reasoning"] = self.reasoning
        if tools:
            body["tools"] = tools
        # Free mode: when a model is busy the next one continues the same conversation.
        chain = [model] + [m for m in self.fallbacks if m != model]
        for attempt in range(3):
            if self.fallbacks:
                rest = chain[3 * attempt % len(chain):] + chain[:3 * attempt % len(chain)]
                body = {**body, "model": rest[0], "models": rest[:3]}
            try:
                return self._send(body, full=True)
            except RuntimeError as e:
                if self.exhausted or attempt == 2 or "upstream" not in str(e):
                    raise
                time.sleep(self.busy_wait)

    def _send(self, body, full=False):
        self.calls += 1
        try:
            r = _request(OPENROUTER, method="POST", headers=self.h, body=body, retries=self.retries,
                         timeout=self.timeout)
        except RuntimeError as e:
            if " 429" in str(e) or "upstream" in str(e):
                # A busy upstream provider is temporary; the account's own daily cap is
                # not. Stop after 6 busy failures in a row to protect the daily quota.
                self.busy += 1
                if "upstream" not in str(e) or self.busy >= 6:
                    self.exhausted = True
            raise
        self.busy = 0
        self.cost += float((r.get("usage") or {}).get("cost") or 0)
        msg = r["choices"][0]["message"]
        if full:
            self.answered_by[r.get("model") or "?"] = self.answered_by.get(r.get("model") or "?", 0) + 1
            return msg
        return msg.get("content") or ""
