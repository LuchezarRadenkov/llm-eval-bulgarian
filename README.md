# llm-eval-bulgarian

Comparing a few LLMs on 36 small tasks in Bulgarian (sentiment, JSON extraction, QA over text, word problems): quality, cost and latency.

Scoring is done in code where possible, LLM judge only for free-text answers. Results are cached so a stopped run can continue, and there's a budget limit.

## Run

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
python run_eval.py --estimate     # cost estimate
python run_eval.py --repeats 3
pytest
```

Or `llm_eval.ipynb` in Colab (runs with mock models if there's no key).

## Results

| model | quality | $ / 1k tasks | p50 latency |
|---|---|---|---|
| Haiku 5.5 | | | |
| Sonnet 5.5 | | | |
| Opus 5.5 (low) | | | |
| Opus 5.5 (medium) | | | |
| Qwen2.5-3B (T4) | | 0 | |
