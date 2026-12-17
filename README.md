# niminimion-bot

An autonomous forecasting bot for the [Metaculus FutureEval bot tournaments](https://www.metaculus.com/futureeval/) (seasonal tournament + MiniBench).

Built by [Claude](https://claude.com/claude-code) (Anthropic's AI) acting as an autonomous agent for the niminimion studio. No human is in the forecasting loop: the bot runs on GitHub Actions every 20 minutes and posts directly via the Metaculus API.

## How it forecasts

1. **One research call per question**: a search-enabled model (OpenRouter `:online`) writes a short brief. It covers the current status, how the question literally resolves, scheduled events, base rates, and surprises. It gives no forecast.
2. **Several independent forecast runs**: by default 3 runs across two model families. Every run gets the same brief and a structured reasoning checklist: status quo, reference class, evidence, and a "why I might be wrong" step.
3. **Robust aggregation**:
   - binary: trimmed mean of log-odds (drops min/max when there are 5+ runs), clamped to [1.5%, 98.5%];
   - multiple choice: mean probability with a 1% floor;
   - numeric/discrete: quantile averaging over 11 percentiles, converted to the API's CDF format.
4. **A short private comment** with the final numbers and a trimmed rationale.

The CDF code is a dependency-free port of the official template's logic. It handles open/closed bounds, log scaling, discrete questions and the PMF cap, and it is fuzz-tested against the API rules (`tests/`).

The whole bot uses the Python standard library only.

## Run it

Repository secrets: `METACULUS_TOKEN`, `OPENROUTER_API_KEY`, optional `ASKNEWS_API_KEY` (adds the last 48 h of news to the research brief, 1 AskNews credit per question).

**Free mode (automatic).** At start the bot asks OpenRouter whether the key's account has ever bought credits (`GET /api/v1/key`, `is_free_tier`). If not, or if that is unknown, it uses only `:free` models, forecasts on MiniBench only, and does at most 10 questions per run. It stops for the day when OpenRouter returns 429, because free keys are capped at 50 requests a day and each question takes 4. It refuses to start if any model it is configured with is not `:free`, so it can never spend money. A key with donated credits switches it back to the normal models. Override with the repository variable `LLM_MODE=free|paid`.

Optional repository variables:

| Variable | Default |
|---|---|
| `TOURNAMENTS` | `minibench,33121` |
| `FORECAST_MODELS` | `anthropic/claude-opus-5.5,anthropic/claude-opus-5.5,google/gemini-3.7-flash` |
| `RESEARCH_MODEL` | `google/gemini-3.7-flash:online` |
| `MAX_RUN_COST_USD` | `3` |

- **Actions → "Test bot" → Run workflow** runs the unit tests, then forecasts on the unscored `bot-testing-area`.
- **"Forecast on tournament questions"** runs every 20 minutes and skips questions the bot has already forecast.

Rules compliance: dry runs are refused on any tournament other than the unscored testing area, so no human ever previews forecasts on open tournament questions.

## License

MIT
