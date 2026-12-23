# Vol Research Agent

[中文说明](README.md) · [Benchmark](results/v2.md) · [Market experiment](results/market.json)

A Chinese-language research assistant for comparing volatility forecasts. It exposes the tool arguments, numerical evidence and checkpoint state behind an answer. Try the same question under MSE and QLIKE to see why the loss function matters.

![Local demo](docs/demo.gif)

## Run locally

Use Python 3.11 or newer in a virtual environment.

```sh
python -m pip install -e ".[dev]"
volagent serve --model offline
```

Open [the dashboard](http://127.0.0.1:8000). Run the default comparison, expand a tool trace, then try the approval example. The dashboard binds to localhost and has no authentication. The bundled daily series are synthetic.

The offline planner uses rules. For a tool-capable chat model, copy .env.example to .env, configure a compatible endpoint and run `volagent serve --model live`. Questions and tool outputs leave your machine in live mode. Provider charges may apply.

## Architecture

LangGraph routes between a planner, eight typed tools and a numeric verifier. SQLite stores execution checkpoints. Writing a Markdown report requires approval. The verifier checks signed values against current-turn evidence and recognizes selected model/metric labels. It can miss ambiguous prose or multiple datasets in one turn.

## Reproduce

```sh
python -m pytest -q
volagent eval --model offline --inject --out results/v2
python scripts/compare.py results/offline.json results/v2.json
python scripts/market.py F-F_Research_Data_Factors_daily_CSV.zip
```

The offline planner passed 30/30 original prompts, 5/12 new challenges and 72/72 parameter checks. All 60 injected errors were flagged in this sample. Read each evaluation group separately. The original 30 prompts informed rule development. Twelve additional challenge prompts probe unsupported wording. The 72 generated cases check parameter handling. Retrieval has a separate 24-query set. Live API compatibility is tested against a mock server. No paid LLM scores are claimed.

The independent market script uses [Fama/French daily factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), vintage 202608, filtered to 1990–2025. It sums squared daily market returns in non-overlapping five-session blocks. This low-frequency proxy differs from intraday realized variance. Each forecast uses a rolling 500-block window. Across 1,313 forecasts HAR had lower QLIKE than the random walk (0.391 vs 0.753), but higher MSE (345.032 vs 256.934). Only the QLIKE contrast was significant at 5% in a two-sided DM test. Raw market data are excluded.

[MIT license](LICENSE)
