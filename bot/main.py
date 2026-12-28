"""niminimion-bot: an autonomous Metaculus FutureEval forecasting bot.

Pipeline per open question: one web-research call -> N independent forecast
runs (mixed models) -> robust aggregation -> post forecast + short private
comment. No human is in the loop. Configuration is via environment variables
(see README). Standard library only.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import os
import sys
import time
import traceback

from . import agent
from . import aggregate as agg
from . import prompts
from .cdf import DEFAULT_CDF_SIZE, build_cdf, validate_cdf
from .clients import AskNews, Metaculus, OpenRouter

PCTS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
# Competition rules: a human must never preview forecasts on open tournament
# questions, so dry runs are only allowed on the unscored testing area.
SAFE_TEST_TOURNAMENTS = {"bot-testing-area", "32977"}

# Free mode: used while we only have a personal OpenRouter key that never bought
# credits (no Metaculus-donated credits yet). Only ':free' models, so the run can
# never cost money. OpenRouter caps such keys at 50 requests/day and 20/min
# (https://openrouter.ai/docs/api-reference/limits); one question = 4 requests.
FREE_RESEARCH_MODEL = "z-ai/glm-5.3:free"
FREE_FORECAST_MODELS = ["z-ai/glm-5.3:free", "prime-intellect/intellect-4:free",
                        "google/gemma-4-31b-it:free"]
# Backups from other providers, so one overloaded provider does not stop a question.
FREE_FALLBACKS = ["z-ai/glm-5.3:free", "prime-intellect/intellect-4:free",
                  "recursive/flint-v1.1:free", "nvidia/nemotron-3-ultra-550b-a55b:free",
                  "google/gemma-4-31b-it:free", "google/gemma-4-26b-a4b-it:free"]
FREE_TOURNAMENTS = ["33232", "minibench"]  # Spring 2027 season first (opens 2027-01-25)
FREE_MAX_QUESTIONS = 10
# The free key allows 50 model calls a day. Before the season MiniBench gets shorter runs so that
# all its questions fit; once the season opens the whole allowance goes to the season.
SEASON_START = "2027-01-25"
MINIBENCH_TURNS = 6


def env(name, default=""):
    # GitHub passes unset repository variables as empty strings -> use default
    return (os.environ.get(name) or default).strip()


def cfg():
    return {
        "llm_mode": env("LLM_MODE", "auto").lower(),  # auto | free | paid
        "tournaments_set": bool(env("TOURNAMENTS")),
        "research_set": bool(env("RESEARCH_MODEL")),
        "models_set": bool(env("FORECAST_MODELS")),
        "questions_set": bool(env("MAX_QUESTIONS")),
        "tournaments": [t for t in env("TOURNAMENTS", "minibench,33121").split(",") if t],
        "research_model": env("RESEARCH_MODEL", "google/gemini-3.7-flash:online"),
        "forecast_models": [m for m in env(
            "FORECAST_MODELS",
            "anthropic/claude-opus-5.5,anthropic/claude-opus-5.5,google/gemini-3.7-flash",
        ).split(",") if m],
        # agent = the model researches with tools by itself; pipeline = fixed steps
        "strategy": env("STRATEGY", "agent").lower(),
        "agent_model": env("AGENT_MODEL"),
        "agent_turns": int(env("AGENT_TURNS", "10")),
        "extremize": float(env("EXTREMIZE", "1.0")),
        "dry_run": env("DRY_RUN", "0") == "1",
        "skip_done": env("SKIP_ALREADY_FORECAST", "1") == "1",
        "max_questions": int(env("MAX_QUESTIONS", "15")),
        # Do not start another question after this many minutes (0 = no limit), so the
        # run ends by itself before the job time limit kills it.
        "max_minutes": float(env("MAX_RUN_MINUTES", "0")),
        "max_cost": float(env("MAX_RUN_COST_USD", "5")),
    }


def resolve_mode(c, key_info):
    """auto -> free unless OpenRouter says this key's account has bought credits."""
    if c["llm_mode"] in ("free", "paid"):
        return c["llm_mode"]
    return "paid" if key_info.get("is_free_tier") is False else "free"


def apply_free_mode(c):
    """Switch to ':free' models; refuse any configured model that could cost money."""
    if not c["research_set"]:
        c["research_model"] = FREE_RESEARCH_MODEL
    if not c["models_set"]:
        c["forecast_models"] = list(FREE_FORECAST_MODELS)
    if not c["tournaments_set"]:
        c["tournaments"] = list(FREE_TOURNAMENTS)
    if not c["questions_set"]:
        c["max_questions"] = FREE_MAX_QUESTIONS
    if not c["agent_model"]:
        c["agent_model"] = FREE_RESEARCH_MODEL
    paid = [m for m in [c["research_model"], c["agent_model"], *c["forecast_models"]]
            if not m.endswith(":free")]
    if paid:
        sys.exit(f"free mode: refusing non-free models {paid}")
    return c


def text_fields(q):
    return dict(
        title=q.get("title", ""),
        background=(q.get("description") or "")[:6000],
        criteria=q.get("resolution_criteria") or "",
        fine_print=q.get("fine_print") or "",
        today=dt.date.today().isoformat(),
        extra="",
    )


def numeric_meta(q):
    s = q["scaling"]
    lo, hi, zp = s["range_min"], s["range_max"], s.get("zero_point")
    size = DEFAULT_CDF_SIZE
    if q["type"] == "discrete" and s.get("inbound_outcome_count"):
        size = int(s["inbound_outcome_count"]) + 1
    return lo, hi, zp, bool(q.get("open_lower_bound")), bool(q.get("open_upper_bound")), size


def agent_runs(llm, model, prompt, parse, turns):
    """Same return shape as run_parallel, for a single agent run."""
    old, llm.timeout = getattr(llm, "timeout", None), 240  # one turn, not a whole answer
    try:
        value, text, trail = agent.run(llm, model, prompt, parse, turns)
    except RuntimeError as e:  # tried again on the next check while the question is open
        print(f"  ! agent {model}: {e}")
        return [], []
    finally:
        llm.timeout = old
    print(f"  agent: {len(trail)} look-ups, {getattr(llm, 'calls', 0)} model calls so far, "
          f"answered by {getattr(llm, 'answered_by', {})}")
    if value is None:
        return [], []
    return [value], [(model, "Looked up:\n" + "\n".join(trail[:8]) + "\n\n" + text)]


def run_parallel(llm, models, prompt, parse):
    """Run one prompt on several models concurrently; keep parsable answers."""
    results, raws = [], []
    with cf.ThreadPoolExecutor(max_workers=len(models)) as ex:
        futs = {ex.submit(llm.chat, m, prompt, 0.7): m for m in models}
        for f in cf.as_completed(futs):
            m = futs[f]
            try:
                txt = f.result()
            except Exception as e:  # one failing model must not kill the question
                print(f"  ! {m}: {e}")
                continue
            val = parse(txt)
            if val is None:
                print(f"  ! {m}: could not parse answer ({len(txt or '')} characters)")
                continue
            results.append(val)
            raws.append((m, txt))
    return results, raws


def forecast_question(q, llm, c, news=None):
    f = text_fields(q)
    qtype = q["type"]
    if qtype == "numeric" or qtype == "discrete":
        lo, hi, zp, olo, ohi, size = numeric_meta(q)
        f["extra"] = (f"Question range: {lo} to {hi} ({'open' if olo else 'closed'} lower bound, "
                      f"{'open' if ohi else 'closed'} upper bound).")
    if qtype == "multiple_choice":
        f["extra"] = "Options: " + "; ".join(q["options"])

    use_agent = c.get("strategy") == "agent" and c.get("agent_model")
    if use_agent:
        research = "(do your own research with the tools)"
    else:
        try:
            research = llm.chat(c["research_model"], prompts.RESEARCH.format(**f), 0.2)
        except Exception as e:
            print(f"  ! research failed: {e}")
            research = "(research unavailable)"
    if getattr(llm, "exhausted", False):
        return None  # out of LLM quota: don't spend an AskNews credit on this question
    if news is not None:
        try:
            latest = news.latest(f"{f['title']} {f['criteria'][:200]}")
            if latest:
                research += "\n\nLatest news (AskNews, last 48h):\n" + latest[:5000]
        except Exception as e:
            print(f"  ! asknews failed: {e}")
    f["research"] = research[:12000]
    models = [c["agent_model"]] if use_agent else c["forecast_models"]
    if use_agent:
        def run(llm, models, prompt, parse):
            return agent_runs(llm, models[0], prompt, parse, c["agent_turns"])
    else:
        run = run_parallel

    if qtype == "binary":
        vals, raws = run(llm, models, prompts.BINARY.format(**f), agg.parse_binary)
        if not vals:
            return None
        p = agg.combine_binary(vals, c["extremize"])
        payload = {"probability_yes": p, "probability_yes_per_category": None,
                   "continuous_cdf": None}
        detail = f"runs: {', '.join(f'{v:.0%}' for v in vals)} -> {p:.1%}"

    elif qtype == "multiple_choice":
        opts = q["options"]
        f["options_list"] = "\n".join(f"Option_{i + 1}: {o}" for i, o in enumerate(opts))
        f["format_lines"] = "\n".join(f"Option_{i + 1}: NN%" for i in range(len(opts)))
        vals, raws = run(llm, models, prompts.MULTIPLE_CHOICE.format(**f),
                         lambda t: agg.parse_multiple_choice(t, opts))
        if not vals:
            return None
        probs = agg.combine_multiple_choice(vals)
        payload = {"probability_yes": None,
                   "probability_yes_per_category": dict(zip(opts, probs)),
                   "continuous_cdf": None}
        detail = "; ".join(f"{o}: {p:.0%}" for o, p in zip(opts, probs))

    elif qtype in ("numeric", "discrete"):
        f["units"] = q.get("unit") or "not stated (infer from the question)"
        bounds = []
        if not olo:
            bounds.append(f"The outcome cannot be lower than {lo}.")
        if not ohi:
            bounds.append(f"The outcome cannot be higher than {hi}.")
        f["bounds"] = " ".join(bounds)
        f["format_lines"] = "\n".join(f"Percentile {p}: X" for p in PCTS)
        vals, raws = run(llm, models, prompts.NUMERIC.format(**f),
                         lambda t: agg.parse_percentiles(t, PCTS))
        if not vals:
            return None
        pct = agg.combine_percentiles(vals)
        cdf = build_cdf(pct, lo=lo, hi=hi, zp=zp, open_lo=olo, open_hi=ohi, cdf_size=size)
        errs = validate_cdf(cdf, olo, ohi)
        if errs:
            raise ValueError(f"invalid cdf: {errs}")
        payload = {"probability_yes": None, "probability_yes_per_category": None,
                   "continuous_cdf": cdf}
        detail = "median≈{:.4g}, 10–90%: {:.4g} – {:.4g}".format(pct[0.5], pct[0.1], pct[0.9])
    else:
        print(f"  - unsupported type {qtype}")
        return None

    comment = make_comment(research, raws, detail, len(vals), len(models))
    return payload, comment, detail


def make_comment(research, raws, detail, n_ok, n_all):
    """Short private comment: final numbers + a trimmed rationale (no spam)."""
    rationale = ""
    if raws:
        txt = raws[0][1].strip()
        rationale = txt[:900] + ("…" if len(txt) > 900 else "")
    return (f"niminimion-bot (automated; {n_ok}/{n_all} model runs aggregated by trimmed "
            f"mean log-odds / quantile averaging).\nForecast: {detail}\n\n"
            f"Key research (truncated):\n{research[:500]}\n\nSample rationale:\n{rationale}")


def already_forecast(post):
    try:
        return post["question"]["my_forecasts"]["latest"]["forecast_values"] is not None
    except (KeyError, TypeError):
        return False


def closing_first(posts):
    """Questions that close soonest go first; unknown closing times go last."""
    return sorted(posts, key=lambda p: (p.get("question") or {}).get("scheduled_close_time")
                  or p.get("scheduled_close_time") or "9999")


def free_plan(tournaments, turns, today):
    """[(tournament, agent turns)] for free mode."""
    return [(t, min(turns, MINIBENCH_TURNS) if t == "minibench" else turns)
            for t in tournaments if t != "minibench" or today < SEASON_START]


def is_practice(post):
    return (post.get("title") or (post.get("question") or {}).get("title") or "").startswith("[PRACTICE]")


def out_of_time(c, started, now):
    return c["max_minutes"] > 0 and now - started >= c["max_minutes"] * 60


def finish(done):
    """Smoke test only: a run without a single forecast must show up as a failure."""
    if done == 0 and env("REQUIRE_FORECAST") == "1":
        sys.exit("no forecast was produced")


def main():
    started = time.monotonic()
    c = cfg()
    token, key = env("METACULUS_TOKEN"), env("OPENROUTER_API_KEY")
    if not token or not key:
        # Not configured yet: skip quietly instead of failing every 20 minutes.
        print("METACULUS_TOKEN / OPENROUTER_API_KEY not set - nothing to do")
        return
    if c["dry_run"] and any(t not in SAFE_TEST_TOURNAMENTS for t in c["tournaments"]):
        # Previewing forecasts on open prize questions would put a human in the loop.
        sys.exit("DRY_RUN is not allowed on prize tournaments; use bot-testing-area")
    mc, llm = Metaculus(token), OpenRouter(key)
    mode = resolve_mode(c, llm.key_info())
    if mode == "free":
        apply_free_mode(c)
        llm.fallbacks = list(FREE_FALLBACKS)
        llm.retries = 1          # failed attempts may count toward the 50/day cap
        llm.timeout = 420       # free models answer slowly
        llm.reasoning = {"effort": "low"}
        llm.max_tokens = 8000    # these models spend tokens on reasoning first
    print(f"llm_mode={mode}")
    news = AskNews(env("ASKNEWS_API_KEY")) if env("ASKNEWS_API_KEY") else None
    print(f"models={c['forecast_models']} research={c['research_model']} asknews={news is not None}")
    done = 0
    plan = [(t, c["agent_turns"]) for t in c["tournaments"]]
    if mode == "free" and not c["tournaments_set"]:
        plan = free_plan(c["tournaments"], c["agent_turns"], dt.date.today().isoformat())
    for t, c["agent_turns"] in plan:
        try:
            posts = closing_first(mc.open_posts(t))
        except RuntimeError as e:  # one unavailable tournament must not stop the others
            print(f"[{t}] could not list questions: {e}")
            continue
        print(f"[{t}] {len(posts)} open posts")
        for p in posts:
            if (done >= c["max_questions"] or llm.cost >= c["max_cost"]
                    or getattr(llm, "exhausted", False)
                    or out_of_time(c, started, time.monotonic())):
                print(f"stop: minutes={(time.monotonic() - started) / 60:.0f} done={done} cost=${llm.cost:.2f} calls={getattr(llm, 'calls', 0)}"
                      f" exhausted={getattr(llm, 'exhausted', False)}")
                return finish(done)
            if not p.get("question"):
                continue  # group/conditional posts are not supported
            if t not in SAFE_TEST_TOURNAMENTS and is_practice(p):
                continue  # not scored; keep the free calls for real questions
            try:
                post = mc.post(p["id"])
                q = post["question"]
                if q.get("status") != "open":
                    continue
                if c["skip_done"] and already_forecast(post):
                    continue
                print(f"- {p['id']} [{q['type']}] {q['title'][:90]}")
                res = forecast_question(q, llm, c, news)
                if res is None:
                    print("  ! no usable forecast")
                    continue
                payload, comment, detail = res
                print(f"  = {detail}  (spent so far ${llm.cost:.2f})")
                if not c["dry_run"]:
                    mc.forecast(q["id"], payload)
                    mc.comment(p["id"], comment)
                    print(f"  posted https://www.metaculus.com/questions/{p['id']}/")
                done += 1
            except Exception:
                traceback.print_exc()
    print(f"finished: {done} forecast(s), est. LLM cost ${llm.cost:.2f}")
    finish(done)


if __name__ == "__main__":
    main()
