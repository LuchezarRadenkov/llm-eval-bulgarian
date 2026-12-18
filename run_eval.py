"""CLI: пуска сравнението локално (нужен е ANTHROPIC_API_KEY или `ant auth login`).

    python run_eval.py --estimate                      # само оценка на цената, без заявки
    python run_eval.py --repeats 3 --budget 5          # Claude моделите + съдия
    python run_eval.py --models haiku-5.5/medium,sonnet-5.5/low --no-judge
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")

from evalkit import DEFAULT_SPECS, estimate_cost, load_tasks, make_backend, run_eval
from evalkit import analysis
from evalkit.judge import ClaudeJudge

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default="data/tasks.jsonl")
ap.add_argument("--out", default="results/results.jsonl")
ap.add_argument("--models", default=",".join(s.name for s in DEFAULT_SPECS))
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--budget", type=float, default=5.0, help="таван в USD за целия run")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--no-judge", action="store_true")
ap.add_argument("--estimate", action="store_true")
a = ap.parse_args()

tasks = load_tasks(a.tasks)
specs = [s for s in DEFAULT_SPECS if s.name in a.models.split(",")]
print("Оценка на цената (USD):", json.dumps(estimate_cost(tasks, specs, a.repeats), indent=1))
if a.estimate:
    raise SystemExit

judge = None if a.no_judge else ClaudeJudge("claude-opus-5-5", "low")
rows = run_eval(tasks, {s.name: make_backend(s) for s in specs}, a.out, repeats=a.repeats,
                budget_usd=a.budget, workers=a.workers, judge=judge)
df = analysis.to_frame(rows)
summary = analysis.summarize(df)
print(summary.round(3).to_string())
print("Парето фронт:", analysis.pareto_front(summary))
summary.to_csv("results/summary.csv")
for fn, arg, name in ((analysis.plot_pareto, summary, "pareto"), (analysis.plot_categories, summary, "categories"),
                      (analysis.plot_latency, df, "latency")):
    ax = fn(arg)
    ax.figure.tight_layout()
    ax.figure.savefig(f"results/{name}.png", dpi=150)
print("Графиките са в results/")
