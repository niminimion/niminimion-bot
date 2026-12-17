"""Connectivity check for configured secrets (costs at most 1 AskNews credit).

Prints no secret values. Exits non-zero if a configured key is rejected.
"""
import os
import sys

from .clients import AskNews, Metaculus

only = sys.argv[1] if len(sys.argv) > 1 else None  # "metaculus" | "asknews"
ok = True
if only == "asknews":
    pass
elif os.environ.get("METACULUS_TOKEN"):
    try:
        posts = Metaculus(os.environ["METACULUS_TOKEN"]).open_posts("bot-testing-area", limit=5)
        print(f"Metaculus: OK ({len(posts)} open posts in bot-testing-area)")
    except Exception as e:
        ok = False
        print(f"Metaculus: FAILED {str(e)[:200]}")
else:
    print("Metaculus: not set")
    ok = ok and only is None

if only == "metaculus":
    pass
elif os.environ.get("ASKNEWS_API_KEY"):
    a = AskNews(os.environ["ASKNEWS_API_KEY"])
    try:
        txt = a.latest("central bank interest rate decision", n=2)
        print(f"AskNews: OK ({len(txt)} chars, auth scheme {'Bearer' if a.scheme else 'raw'})")
    except Exception as e:
        ok = False
        print(f"AskNews: FAILED {str(e)[:200]}")
else:
    print("AskNews: not set")
    ok = ok and only is None

print("OpenRouter:", "set" if os.environ.get("OPENROUTER_API_KEY") else "not set")
sys.exit(0 if ok else 1)
