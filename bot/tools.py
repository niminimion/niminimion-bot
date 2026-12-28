"""Research tools for the agent: web search and a page reader (stdlib only).

The page reader only opens public http(s) addresses: page text is untrusted and could
ask the model to open internal addresses of the machine the bot runs on.
"""
from __future__ import annotations

import html
import ipaddress
import re
import socket
import urllib.parse
import urllib.request

from .clients import UA, _read, _request
import time

KEENABLE = "https://api.keenable.ai/v1/search/public"  # keyless, 1,000 requests/hour per IP


def web_search(query, n=8):
    r = _request(KEENABLE, method="POST", body={"query": query[:400], "max_results": n},
                 headers={"X-Keenable-Title": "niminimion-bot"}, timeout=30, retries=2)
    rows = []
    for i, x in enumerate(r.get("results") or [], 1):
        text = " ".join((x.get("description") or x.get("snippet") or "").split())
        date = x.get("published_date") or x.get("date") or ""
        rows.append(f"{i}. {x.get('title') or 'Untitled'} {date}\n{x.get('url')}\n{text[:500]}")
    return "\n".join(rows) or "No results."


def check_public(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("only http(s) addresses can be opened")
    for info in socket.getaddrinfo(u.hostname, u.port or 443, proto=socket.IPPROTO_TCP):
        if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global:
            raise ValueError("this address is not public")


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_public(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def html_to_text(raw):
    raw = re.sub(r"(?is)<(script|style|noscript|svg|head)\b.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<(/?(p|div|li|tr|h[1-6])\b[^>]*|br[^>]*)>", "\n", raw)
    raw = re.sub(r"(?i)</t[dh]>", " | ", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    lines = (" ".join(s.split()) for s in text.split("\n"))
    return "\n".join(s for s in lines if s.strip(" |"))


def read_page(url, find="", limit=6000):
    check_public(url)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,*/*;q=0.5"})
    with urllib.request.build_opener(_Redirects).open(req, timeout=25) as r:
        kind = r.headers.get("Content-Type", "")
        if not re.search(r"text|json|xml|csv", kind):
            return f"Cannot read this type of file ({kind[:60]})."
        raw = _read(r, time.monotonic() + 40)[:3_000_000]
        text = raw.decode(r.headers.get_content_charset() or "utf-8", errors="replace")
    if "html" in kind:
        text = html_to_text(text)
    if find and (at := text.lower().find(find.lower())) >= 0:
        start = max(0, at - limit // 3)
        return text[start:start + limit]
    return text[:limit] or "The page has no readable text."


SPECS = [
    {"type": "function", "function": {
        "name": "web_search", "description": "Search the web. Returns titles, URLs and snippets.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_page", "description": "Open one public web page and return its text. "
        "'find' jumps to the first place where that text occurs.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"},
                                                        "find": {"type": "string"}},
                       "required": ["url"]}}},
]


def run_tool(name, args):
    """Tool errors go back to the model as text; they never stop the run."""
    try:
        if name == "web_search":
            return web_search(str(args["query"]))
        if name == "read_page":
            return read_page(str(args["url"]), str(args.get("find") or ""))
        return f"Unknown tool {name}."
    except Exception as e:  # noqa: BLE001
        return f"Tool error: {type(e).__name__}: {str(e)[:200]}"
