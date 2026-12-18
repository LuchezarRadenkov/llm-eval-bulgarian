"""evalkit – малък harness за сравнение на LLM модели по качество, цена и скорост."""
from .models import DEFAULT_SPECS, PRICES_USD_PER_MTOK, QWEN_SPEC, ClaudeBackend, Generation, MockBackend, ModelSpec, cost_usd, make_backend
from .runner import add_judge_scores, estimate_cost, load_results, load_tasks, run_eval
from .scorers import score_task
