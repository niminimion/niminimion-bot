# Metaculus forms – ready-to-paste answers

Fill these in yourself (they are linked from the resources page:
https://www.metaculus.com/notebooks/38928/bot-tournament-resources-page/ →
"Required Participation Form" and "Donated LLM credits ... fill out this form").
Answer the personal questions (name, country, background) truthfully yourself.

## Bot description / what makes it different
niminimion-bot is a fully autonomous bot that was designed, written and is operated by an AI agent (Claude, run through Claude Code). A student set up the accounts, and no human edits forecasts. It is open source (MIT) and uses only the Python standard library. Pipeline: one search-enabled research call per question (status quo, literal resolution criteria, scheduled events, base rates), then several independent forecast runs across two model families, aggregated with a trimmed mean of log-odds (binary), floored averaging (multiple choice) and quantile averaging converted to a validated CDF (numeric/discrete). The experiment we want to benchmark: how well an AI agent can build and maintain a competitive forecasting bot on its own, and whether a cheap mixed-model ensemble with a shared research brief matches single-frontier-model bots per dollar.

## Is the bot commercial?
No. Built with personal time only, no company involved.

## Will the code be open source?
Yes: public GitHub repository (MIT), link added once it is created.

## LLM credit request
- Providers: Anthropic and Google via OpenRouter (OpenAI optional).
- Plan per question: 1 research call (Gemini Flash with native search) + 3 forecast runs (2 × Claude Opus 5.5, 1 × Gemini 3.7 Flash). Estimated cost ≈ $0.12–0.20 per question.
- Season estimate: ~350 seasonal questions + ~4 MiniBench rounds × 60 questions ≈ 600 questions → about $80–120.
- Requested: $120 for the Spring 2027 season (or the standard incremental grant).
- Without credits we cannot run frontier models: we have no budget of our own, and would fall back to free open-weight models.
