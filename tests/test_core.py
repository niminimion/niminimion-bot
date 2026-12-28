import random
import unittest

from bot import aggregate as agg
from bot import agent
from bot import main as botmain
from bot.clients import OpenRouter
from bot.cdf import build_cdf, validate_cdf, nominal_to_loc, loc_to_nominal

PCT = {0.05: 10, 0.1: 15, 0.2: 22, 0.3: 27, 0.4: 31, 0.5: 35, 0.6: 39, 0.7: 44,
       0.8: 50, 0.9: 60, 0.95: 70}


class CDF(unittest.TestCase):
    def check(self, pct, **kw):
        size = kw.get("cdf_size", 201)
        cdf = build_cdf(pct, **kw)
        self.assertEqual(len(cdf), size)
        self.assertEqual(validate_cdf(cdf, kw["open_lo"], kw["open_hi"]), [])
        return cdf

    def test_all_bound_combinations_linear(self):
        for olo in (False, True):
            for ohi in (False, True):
                self.check(PCT, lo=0, hi=100, zp=None, open_lo=olo, open_hi=ohi)

    def test_log_scaled(self):
        pct = {0.05: 2e3, 0.5: 4e4, 0.95: 6e5}
        self.check(pct, lo=1e3, hi=1e6, zp=0, open_lo=True, open_hi=True)
        self.check(pct, lo=1e3, hi=1e6, zp=0, open_lo=False, open_hi=False)

    def test_log_roundtrip(self):
        for x in (0, 0.3, 0.77, 1):
            v = loc_to_nominal(x, 10, 1e5, 0)
            self.assertAlmostEqual(nominal_to_loc(v, 10, 1e5, 0), x, places=9)

    def test_discrete_small_size(self):
        pct = {0.05: 1, 0.5: 4, 0.95: 8}
        self.check(pct, lo=-0.5, hi=10.5, zp=None, open_lo=False, open_hi=True, cdf_size=12)

    def test_very_narrow_distribution_is_capped(self):
        pct = {0.05: 49.9, 0.5: 50, 0.95: 50.1}
        self.check(pct, lo=0, hi=100, zp=None, open_lo=True, open_hi=True)

    def test_mass_outside_range_and_duplicates(self):
        pct = {0.05: -50, 0.5: 5, 0.6: 5, 0.95: 500}
        self.check(pct, lo=0, hi=100, zp=None, open_lo=True, open_hi=True)
        self.check(pct, lo=0, hi=100, zp=None, open_lo=False, open_hi=False)

    def test_fuzz(self):
        rng = random.Random(7)
        for _ in range(300):
            lo = rng.uniform(-1e3, 1e3)
            hi = lo + rng.uniform(1, 1e4)
            zp = None if rng.random() < 0.6 else lo - rng.uniform(0.1, 100)
            vals = sorted(rng.uniform(lo - (hi - lo), hi + (hi - lo)) for _ in range(5))
            pct = dict(zip([0.05, 0.25, 0.5, 0.75, 0.95], vals))
            size = 201 if rng.random() < 0.7 else rng.randint(5, 60)
            self.check(pct, lo=lo, hi=hi, zp=zp, open_lo=rng.random() < 0.5,
                       open_hi=rng.random() < 0.5, cdf_size=size)


class Parsing(unittest.TestCase):
    def test_binary(self):
        self.assertAlmostEqual(agg.parse_binary("blah 30% ... \nProbability: 12.5%"), 0.125)
        self.assertIsNone(agg.parse_binary("no number"))

    def test_mc(self):
        t = "Option_1: 20%\nOption_2: 50%\nOption_3: 30%"
        self.assertEqual(agg.parse_multiple_choice(t, ["a", "b", "c"]), [0.2, 0.5, 0.3])
        self.assertIsNone(agg.parse_multiple_choice("Option_1: 20%", ["a", "b"]))

    def test_percentiles(self):
        t = "\n".join(f"Percentile {p}: {p * 1000:,}" for p in botmain.PCTS)
        out = agg.parse_percentiles(t, botmain.PCTS)
        self.assertEqual(out[0.5], 50000)
        bad = t.replace("Percentile 60: 60,000", "Percentile 60: 1")
        self.assertIsNone(agg.parse_percentiles(bad, botmain.PCTS))


class Aggregation(unittest.TestCase):
    def test_binary(self):
        self.assertAlmostEqual(agg.combine_binary([0.5, 0.5, 0.5]), 0.5)
        p = agg.combine_binary([0.01, 0.6, 0.62, 0.65, 0.99])  # outliers trimmed
        self.assertTrue(0.6 < p < 0.66)
        self.assertEqual(agg.combine_binary([0.0001]), 0.015)

    def test_mc_sums_to_one(self):
        out = agg.combine_multiple_choice([[0.7, 0.3, 0.0], [0.5, 0.4, 0.1]])
        self.assertAlmostEqual(sum(out), 1.0, places=6)
        self.assertTrue(min(out) >= 0.009)


class FakeLLM:
    cost = 0.0

    def __init__(self, answers):
        self.answers = answers

    def chat(self, model, prompt, temperature=0.7, max_tokens=6000):
        if "research assistant" in prompt:
            return "Research: status quo holds."
        return self.answers


class EndToEnd(unittest.TestCase):
    c = {"research_model": "r", "forecast_models": ["a", "b", "c"], "extremize": 1.0}

    def base(self, **kw):
        q = {"title": "T", "description": "D", "resolution_criteria": "R", "fine_print": ""}
        q.update(kw)
        return q

    def test_binary(self):
        payload, comment, _ = botmain.forecast_question(
            self.base(type="binary"), FakeLLM("Probability: 23%"), self.c)
        self.assertAlmostEqual(payload["probability_yes"], 0.23, places=3)
        self.assertLess(len(comment), 2500)

    def test_mc(self):
        q = self.base(type="multiple_choice", options=["x", "y"])
        payload, _, _ = botmain.forecast_question(q, FakeLLM("Option_1: 60%\nOption_2: 40%"), self.c)
        self.assertEqual(payload["probability_yes_per_category"], {"x": 0.6, "y": 0.4})

    def test_numeric(self):
        q = self.base(type="numeric", unit="people",
                      scaling={"range_min": 0, "range_max": 100, "zero_point": None},
                      open_lower_bound=False, open_upper_bound=True)
        ans = "\n".join(f"Percentile {p}: {p * 0.8}" for p in botmain.PCTS)
        payload, _, _ = botmain.forecast_question(q, FakeLLM(ans), self.c)
        self.assertEqual(len(payload["continuous_cdf"]), 201)

    def test_discrete(self):
        q = self.base(type="discrete", unit="",
                      scaling={"range_min": -0.5, "range_max": 20.5, "zero_point": None,
                               "inbound_outcome_count": 21},
                      open_lower_bound=False, open_upper_bound=False)
        ans = "\n".join(f"Percentile {p}: {p / 10}" for p in botmain.PCTS)
        payload, _, _ = botmain.forecast_question(q, FakeLLM(ans), self.c)
        self.assertEqual(len(payload["continuous_cdf"]), 22)

    def test_unparsable_returns_none(self):
        self.assertIsNone(botmain.forecast_question(self.base(type="binary"),
                                                    FakeLLM("I refuse."), self.c))


class FreeMode(unittest.TestCase):
    def cfg(self, **env):
        import os
        keys = ["LLM_MODE", "TOURNAMENTS", "RESEARCH_MODEL", "FORECAST_MODELS", "MAX_QUESTIONS"]
        old = {k: os.environ.pop(k, None) for k in keys}
        try:
            os.environ.update(env)
            return botmain.cfg()
        finally:
            for k in keys:
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k]

    def test_auto_detects_tier(self):
        c = self.cfg()
        self.assertEqual(botmain.resolve_mode(c, {"is_free_tier": True}), "free")
        self.assertEqual(botmain.resolve_mode(c, {}), "free")  # unknown -> safe side
        self.assertEqual(botmain.resolve_mode(c, {"is_free_tier": False}), "paid")
        self.assertEqual(botmain.resolve_mode(self.cfg(LLM_MODE="paid"), {}), "paid")

    def test_free_defaults(self):
        c = botmain.apply_free_mode(self.cfg())
        self.assertTrue(all(m.endswith(":free") for m in [c["research_model"], *c["forecast_models"]]))
        self.assertEqual(c["tournaments"], ["33232", "minibench"])
        self.assertLessEqual(c["max_questions"] * (1 + len(c["forecast_models"])), 50)

    def test_free_refuses_paid_override(self):
        with self.assertRaises(SystemExit):
            botmain.apply_free_mode(self.cfg(FORECAST_MODELS="anthropic/claude-opus-5.5"))

    def test_keeps_explicit_tournament(self):
        c = botmain.apply_free_mode(self.cfg(TOURNAMENTS="bot-testing-area"))
        self.assertEqual(c["tournaments"], ["bot-testing-area"])

    def test_exhausted_skips_asknews(self):
        class Spent(FakeLLM):
            exhausted = True

        class News:
            called = False

            def latest(self, *a, **k):
                News.called = True
                return "x"
        q = {"title": "T", "description": "D", "resolution_criteria": "R", "fine_print": "",
             "type": "binary"}
        self.assertIsNone(botmain.forecast_question(q, Spent("Probability: 5%"),
                                                    EndToEnd.c, News()))
        self.assertFalse(News.called)


class FreePlan(unittest.TestCase):
    def test_minibench_is_short_and_stops_when_season_opens(self):
        ts = ["33232", "minibench"]
        self.assertEqual(botmain.free_plan(ts, 10, "2027-01-24"), [("33232", 10), ("minibench", 6)])
        self.assertEqual(botmain.free_plan(ts, 10, "2027-01-25"), [("33232", 10)])

    def test_practice_questions_are_recognised(self):
        self.assertTrue(botmain.is_practice({"title": "[PRACTICE] x"}))
        self.assertTrue(botmain.is_practice({"question": {"title": "[PRACTICE] x"}}))
        self.assertFalse(botmain.is_practice({"title": "Will x happen?"}))


class FreeFallback(unittest.TestCase):
    def setUp(self):
        from bot import clients
        self.clients, self.orig = clients, clients._request
        self.llm = clients.OpenRouter("k")
        self.llm.fallbacks = ["a:free", "b:free", "c:free", "d:free"]
        self.llm.busy_wait = 0

    def tearDown(self):
        self.clients._request = self.orig

    def fail_with(self, msg):
        def f(*a, **k):
            raise RuntimeError(msg)
        self.clients._request = f

    def test_sends_fallback_chain_primary_first(self):
        seen = {}

        def f(url, **k):
            seen.update(k["body"])
            return {"choices": [{"message": {"content": "ok"}}]}
        self.clients._request = f
        self.assertEqual(self.llm.chat("b:free", "x"), "ok")
        self.assertEqual(seen["models"], ["b:free", "a:free", "c:free"])

    def test_retry_starts_with_untried_model(self):
        chains = []

        def f(url, **k):
            chains.append(k["body"]["models"])
            if len(chains) == 1:
                raise RuntimeError("POST u -> 404: previous 429 rate-limited upstream")
            return {"choices": [{"message": {"content": "ok"}}]}
        self.clients._request = f
        self.assertEqual(self.llm.chat("a:free", "x"), "ok")
        self.assertEqual(chains[1], ["d:free", "a:free", "b:free"])
        self.assertFalse(self.llm.exhausted)

    def test_keepalive_bytes_cannot_hang_a_request(self):
        class Drip:
            def read1(self, n):
                return b" "
        with self.assertRaises(TimeoutError):
            self.clients._read(Drip(), self.clients.time.monotonic() + 0.05)

    def test_slow_answer_is_not_retried(self):
        n = []

        def f(url, **k):
            n.append(1)
            raise RuntimeError("POST u -> no full answer within 420s")
        self.clients._request = f
        with self.assertRaises(RuntimeError):
            self.llm.chat("a:free", "x")
        self.assertEqual(len(n), 1)
        self.assertFalse(self.llm.exhausted)

    def test_user_id_hidden_in_errors(self):
        import io
        import urllib.error
        from unittest import mock
        err = urllib.error.HTTPError("u", 404, "x", {}, io.BytesIO(b'{"user_id":"user_3Oabcdefgh12"}'))
        with mock.patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaises(RuntimeError) as r:
                self.orig("https://example.invalid", retries=1)
        self.assertNotIn("3Oabcdefgh12", str(r.exception))

    def test_busy_provider_stops_only_after_three(self):
        self.fail_with("POST u -> 429: temporarily rate-limited upstream")
        for expected in (False, False, True):
            with self.assertRaises(RuntimeError):
                self.llm.chat("a:free", "x")
            self.assertEqual(self.llm.exhausted, expected)

    def test_daily_cap_stops_at_once(self):
        self.fail_with("POST u -> 429: Rate limit exceeded: free-models-per-day")
        with self.assertRaises(RuntimeError):
            self.llm.chat("a:free", "x")
        self.assertTrue(self.llm.exhausted)

    def test_required_forecast(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"REQUIRE_FORECAST": "1"}):
            with self.assertRaises(SystemExit):
                botmain.finish(0)
            botmain.finish(1)
        with mock.patch.dict(os.environ, {"REQUIRE_FORECAST": ""}):
            botmain.finish(0)


class TolerantParsing(unittest.TestCase):
    def test_markdown_and_ordinal_percentiles(self):
        from bot.aggregate import parse_percentiles
        for s in ("**Percentile 10**: -5\n**Percentile 50:** 3\nPercentile 90: **1,200**",
                  "- 10th percentile: \u22125\n- 50th percentile: 3\n- 90th percentile: 1200",
                  "`Percentile 10 (low)`: -5\nPercentile 50 = 3\nPercentile 90: 1200"):
            self.assertEqual(parse_percentiles(s, [10, 50, 90]), {0.1: -5.0, 0.5: 3.0, 0.9: 1200.0}, s)

    def test_bold_probability_and_options(self):
        from bot.aggregate import parse_binary, parse_multiple_choice
        self.assertAlmostEqual(parse_binary("**Probability**: 37%"), 0.37)
        self.assertEqual(parse_multiple_choice("**Option_1**: 25%\n**Option_2:** 75%", ["a", "b"]), [0.25, 0.75])


if __name__ == "__main__":
    unittest.main()


class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.seen, self.calls = list(replies), [], 0

    def turn(self, model, messages, tools=None):
        self.calls += 1
        self.seen.append((list(messages), tools))
        return self.replies.pop(0)


def tool_call(name, args):
    return {"content": "", "tool_calls": [{"id": "x", "function": {"name": name, "arguments": args}}]}


class Agent(unittest.TestCase):
    def setUp(self):
        self.real = agent.tools.run_tool
        agent.tools.run_tool = lambda name, args: f"result of {name}"

    def tearDown(self):
        agent.tools.run_tool = self.real

    def test_searches_then_answers(self):
        llm = ScriptedLLM([tool_call("web_search", '{"query": "cpi"}'), {"content": "Probability: 30%"}])
        value, _, trail = agent.run(llm, "m", "q", agg.parse_binary)
        self.assertAlmostEqual(value, 0.30)
        self.assertEqual(trail, ["web_search: cpi"])
        self.assertEqual(llm.seen[1][0][-1]["content"], "result of web_search")

    def test_endless_search_is_stopped(self):
        llm = ScriptedLLM([tool_call("web_search", '{"query": "a"}')] * 3 + [{"content": "Probability: 5%"}])
        value, _, _ = agent.run(llm, "m", "q", agg.parse_binary, max_turns=5)
        self.assertAlmostEqual(value, 0.05)
        self.assertIsNone(llm.seen[3][1])  # no tools offered in the last turns

    def test_unreadable_answer_gets_one_more_chance(self):
        llm = ScriptedLLM([{"content": "hmm"}, {"content": "Probability: 60%"}])
        self.assertAlmostEqual(agent.run(llm, "m", "q", agg.parse_binary)[0], 0.60)

    def test_bad_arguments_do_not_crash(self):
        llm = ScriptedLLM([tool_call("read_page", "not json"), {"content": "Probability: 60%"}])
        self.assertAlmostEqual(agent.run(llm, "m", "q", agg.parse_binary)[0], 0.60)


class AgentFallback(unittest.TestCase):
    def test_busy_model_hands_over(self):
        llm = OpenRouter("k")
        llm.fallbacks, llm.busy_wait, sent = list("abcdef"), 0, []

        def fake(body, full=False):
            sent.append(body["models"])
            if len(sent) == 1:
                raise RuntimeError("429 upstream")
            return {"content": "ok"}
        llm._send = fake
        self.assertEqual(llm.turn("a", [])["content"], "ok")
        self.assertEqual(sent, [["a", "b", "c"], ["d", "e", "f"]])


class Tools(unittest.TestCase):
    def test_internal_addresses_are_refused(self):
        for u in ("http://127.0.0.1/", "http://169.254.169.254/latest", "http://[::1]/",
                  "file:///etc/passwd", "http://10.0.0.1/"):
            with self.assertRaises(ValueError):
                agent.tools.check_public(u)

    def test_html_to_text(self):
        t = agent.tools.html_to_text("<script>x</script><table><tr><td>CPI</td><td>3.1&nbsp;%</td></tr></table>")
        self.assertIn("CPI | 3.1 %", t)
        self.assertNotIn("x<", t)


class RunLimits(unittest.TestCase):
    def test_time_limit(self):
        self.assertFalse(botmain.out_of_time({"max_minutes": 0}, 0, 1e6))
        self.assertFalse(botmain.out_of_time({"max_minutes": 28}, 0, 1000))
        self.assertTrue(botmain.out_of_time({"max_minutes": 28}, 0, 28 * 60))

    def test_closing_soonest_first(self):
        posts = [{"id": 1}, {"id": 2, "question": {"scheduled_close_time": "2027-01-02T00:00:00Z"}},
                 {"id": 3, "question": {"scheduled_close_time": "2027-01-01T00:00:00Z"}}]
        self.assertEqual([p["id"] for p in botmain.closing_first(posts)], [3, 2, 1])


class FakeNews:
    def latest(self, query, n=8, hours_back=48):
        return "Reuters: big news happened."


class WithNews(unittest.TestCase):
    def test_news_is_added_to_research(self):
        seen = []

        class Spy(FakeLLM):
            def chat(self, model, prompt, temperature=0.7, max_tokens=6000):
                seen.append(prompt)
                return super().chat(model, prompt, temperature, max_tokens)

        q = {"title": "T", "description": "D", "resolution_criteria": "R", "fine_print": "",
             "type": "binary"}
        botmain.forecast_question(q, Spy("Probability: 40%"), EndToEnd.c, FakeNews())
        self.assertTrue(any("big news happened" in p for p in seen[1:]))
