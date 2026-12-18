"""Пуска всички (модел × задача × повторение), записва всеки резултат в JSONL веднага.

* Кеш/резюме: ако файлът с резултати вече има реда (model, task_id, repeat), не го пускаме
  пак -> прекъснат run продължава оттам, където е спрял, и не плащаш два пъти.
* Бюджет: спира да праща нови заявки, щом похарченото (вкл. от кеша) мине budget_usd.
* Паралелност: Claude заявките са I/O -> нишки. Локалният модел -> workers=1.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from .models import PRICES_USD_PER_MTOK, ModelSpec, cost_usd
from .scorers import score_task


def load_tasks(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_results(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# Груба оценка преди пускане. Предположения: ~3 знака на токен за български текст (провери с
# client.messages.count_tokens) и среден изход (вкл. thinking) според effort.
ASSUMED_OUTPUT_TOKENS = {None: 300, "low": 300, "medium": 700, "high": 1500, "xhigh": 2500, "max": 4000}


def estimate_cost(tasks: list[dict], specs: list[ModelSpec], repeats: int, chars_per_token: float = 3.0) -> dict:
    est = {}
    for s in specs:
        if s.model_id not in PRICES_USD_PER_MTOK:
            est[s.name] = 0.0
            continue
        total = 0.0
        for t in tasks:
            total += cost_usd(s.model_id, int(len(t["prompt"]) / chars_per_token), ASSUMED_OUTPUT_TOKENS.get(s.effort, 300))
        est[s.name] = round(total * repeats, 4)
    est["TOTAL"] = round(sum(est.values()), 4)
    return est


class BudgetExceeded(RuntimeError):
    pass


def run_eval(tasks: list[dict], backends: dict, results_path, repeats: int = 3, budget_usd: float | None = None,
             workers: int = 4, judge=None, progress: bool = True) -> list[dict]:
    """backends: {"opus-5.5/low": backend, ...}. Връща ВСИЧКИ редове (стари + нови) за тези модели."""
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_results(results_path)
    seen = {(r["model"], r["task_id"], r["repeat"]) for r in done}
    spent = sum(r.get("cost_usd", 0) + (r.get("judge_cost_usd") or 0) for r in done)
    lock = threading.Lock()
    state = {"spent": spent, "stopped": False}

    jobs = [(name, t, rep) for rep in range(repeats) for name in backends for t in tasks
            if (name, t["id"], rep) not in seen]
    if progress:
        print(f"{len(seen)} реда в кеша, {len(jobs)} за пускане; похарчено досега ${spent:.4f}")

    def one(name, task, rep):
        if state["stopped"]:
            return None
        backend = backends[name]
        gen = backend.generate(task["prompt"], task.get("json_schema"))
        row = {"model": name, "model_id": backend.spec.model_id, "effort": backend.spec.effort,
               "task_id": task["id"], "category": task["category"], "repeat": rep, **asdict(gen)}
        sc = score_task(task, gen.text) if gen.error is None else {"score": 0.0, "parse_ok": False}
        row.update({k: v for k, v in sc.items()})
        if judge is not None and task["scorer"] == "qa" and gen.error is None:
            try:
                row.update(judge(task, gen.text))
                row["judge_model"] = judge.name
            except Exception as e:  # съдията не бива да убие целия run
                row.update({"judge_score": None, "judge_reason": f"judge_error: {e}"})
        with lock:
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            state["spent"] += row["cost_usd"] + (row.get("judge_cost_usd") or 0)
            if budget_usd is not None and state["spent"] >= budget_usd:
                state["stopped"] = True
        return row

    new = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(one, *j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            if fu.result() is not None:
                new += 1
            if progress and (i % 25 == 0 or i == len(futs)):
                print(f"  {i}/{len(futs)}  ${state['spent']:.4f}")
    if progress:
        print(f"Готово: {new} нови реда. Общо похарчено: ${state['spent']:.4f}")
    if state["stopped"]:
        print(f"⚠️ Спряно при бюджет ${budget_usd}. Пусни пак с по-голям бюджет – готовите редове са в кеша.")
    names = set(backends)
    return [r for r in load_results(results_path) if r["model"] in names]


def add_judge_scores(results_path, tasks: list[dict], judge, out_path=None, models=None) -> list[dict]:
    """Оценява наготово записани QA отговори с (друг) съдия – напр. за проверка на съгласието между съдии."""
    by_id = {t["id"]: t for t in tasks}
    rows = load_results(results_path)
    out = []
    for r in rows:
        if r["category"] != "qa" or r.get("error") or (models and r["model"] not in models):
            continue
        j = judge(by_id[r["task_id"]], r["text"])
        out.append({"model": r["model"], "task_id": r["task_id"], "repeat": r["repeat"], **j, "judge_model": judge.name})
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return out
