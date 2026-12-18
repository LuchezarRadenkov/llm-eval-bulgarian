"""Таблици, доверителни интервали, Парето фронт и графики от редовете с резултати."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ["sentiment", "extraction", "qa", "reasoning"]
# Фиксиран категориален ред (цветът следва модела, не ранга). Валидирана палитра за светъл фон.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def to_frame(rows: list[dict], qa_metric: str = "judge") -> pd.DataFrame:
    """Добавя колона quality: за QA – оценката на съдията (ако я има), иначе keyword оценката."""
    df = pd.DataFrame(rows)
    df["quality"] = df["score"].astype(float)
    if qa_metric == "judge" and "judge_score" in df:
        m = (df["category"] == "qa") & df["judge_score"].notna()
        df.loc[m, "quality"] = df.loc[m, "judge_score"].astype(float)
    return df


def _task_means(d: pd.DataFrame) -> pd.DataFrame:
    """Средно по повторения за всяка задача -> един ред на (задача)."""
    return d.groupby(["task_id", "category"], as_index=False)["quality"].mean()


def macro_quality(task_means: pd.DataFrame) -> float:
    """Средно по категории (всяка категория тежи еднакво, без значение колко задачи има)."""
    return float(task_means.groupby("category")["quality"].mean().mean())


def bootstrap_ci(task_means: pd.DataFrame, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Bootstrap по ЗАДАЧИ (стратифициран по категория): колко би мръднала оценката с друг набор задачи."""
    rng = np.random.default_rng(seed)
    groups = [g["quality"].to_numpy() for _, g in task_means.groupby("category")]
    stats = [np.mean([rng.choice(g, size=len(g), replace=True).mean() for g in groups]) for _ in range(n)]
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def summarize(df: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    out = []
    for model, d in df.groupby("model", sort=False):
        tm = _task_means(d)
        lo, hi = bootstrap_ci(tm, n=n_boot)
        per_rep = [macro_quality(_task_means(r)) for _, r in d.groupby("repeat")]
        # консистентност: дял от задачите, при които всички повторения дават една и съща оценка
        consist = d.groupby("task_id")["quality"].nunique().eq(1).mean()
        js = d[d["category"] == "extraction"]
        row = {
            "model": model,
            "quality": macro_quality(tm), "ci_low": lo, "ci_high": hi,
            "run_std": float(np.std(per_rep, ddof=1)) if len(per_rep) > 1 else 0.0,
            "consistency": float(consist),
            **{f"q_{c}": float(tm[tm.category == c]["quality"].mean()) for c in CATEGORIES if c in set(tm.category)},
            "usd_per_1k_tasks": float(d["cost_usd"].mean() * 1000),
            "total_usd": float(d["cost_usd"].sum()),
            "latency_p50_s": float(d["latency_s"].median()),
            "latency_p95_s": float(d["latency_s"].quantile(0.95)),
            "out_tokens_mean": float(d["output_tokens"].mean()),
            "error_rate": float(d["error"].notna().mean()) if "error" in d else 0.0,
            "json_valid": float(js["parse_ok"].mean()) if len(js) else np.nan,
            "n_rows": len(d),
        }
        out.append(row)
    return pd.DataFrame(out).set_index("model")


def pareto_front(summary: pd.DataFrame, cost_col: str = "usd_per_1k_tasks", q_col: str = "quality") -> list[str]:
    """Модел е на фронта, ако никой друг не е едновременно поне толкова евтин И поне толкова добър (и строго по-добър в едното)."""
    front = []
    for m, r in summary.iterrows():
        dominated = any(
            (o[cost_col] <= r[cost_col] and o[q_col] >= r[q_col]) and (o[cost_col] < r[cost_col] or o[q_col] > r[q_col])
            for n, o in summary.iterrows() if n != m)
        if not dominated:
            front.append(m)
    return front


def paired_diff(df: pd.DataFrame, a: str, b: str, n: int = 5000, seed: int = 0) -> dict:
    """Сдвоено сравнение A - B върху ЕДНИ И СЪЩИ задачи (по-чувствително от две отделни CI).

    p_a_better = дял от bootstrap пробите, в които A > B. Близо до 0.5 -> няма реална разлика.
    """
    ta = _task_means(df[df.model == a]).set_index("task_id")["quality"]
    tb = _task_means(df[df.model == b]).set_index("task_id")["quality"]
    common = ta.index.intersection(tb.index)
    diff = (ta[common] - tb[common]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(n)])
    return {"a": a, "b": b, "mean_diff": float(diff.mean()), "ci_low": float(np.quantile(boots, 0.025)),
            "ci_high": float(np.quantile(boots, 0.975)), "p_a_better": float((boots > 0).mean()),
            "n_tasks": int(len(diff))}


def _spearman(x: pd.Series, y: pd.Series) -> float:
    """Спирман = Пиърсън върху ранговете (без да изискваме scipy)."""
    return float(x.rank().corr(y.rank()))


def judge_vs_keywords(df: pd.DataFrame) -> dict:
    """Доколко LLM-съдията и евтиният keyword scorer са съгласни на QA (sanity check на съдията)."""
    if "judge_score" not in df:
        return {"n": 0}
    d = df[(df.category == "qa") & df["judge_score"].notna()]
    if len(d) < 3:
        return {"n": len(d)}
    return {"n": len(d), "spearman": float(_spearman(d["score"], d["judge_score"])),
            "agree_pass": float(((d["score"] >= 0.5) == (d["judge_score"] >= 0.5)).mean())}


def judge_agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Съгласие между два съдии върху едни и същи отговори (оценки 1..5)."""
    m = a.merge(b, on=["model", "task_id", "repeat"], suffixes=("_a", "_b"))
    if not len(m):
        return {"n": 0}
    x, y = m["judge_raw_a"], m["judge_raw_b"]
    return {"n": len(m), "exact": float((x == y).mean()), "within_1": float(((x - y).abs() <= 1).mean()),
            "spearman": float(_spearman(x, y)), "mean_a_minus_b": float((x - y).mean())}


# --- графики -------------------------------------------------------------------
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def color_map(models) -> dict:
    return {m: SERIES_COLORS[i % len(SERIES_COLORS)] for i, m in enumerate(models)}


def plot_pareto(summary: pd.DataFrame, ax=None, colors=None):
    """Качество (y) срещу цена за 1000 задачи (x, лог. скала). Линията свързва Парето фронта."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    colors = colors or color_map(summary.index)
    s = summary.copy()
    s["x"] = s["usd_per_1k_tasks"].clip(lower=1e-3)   # безплатните модели – вляво на ръба
    for m, r in s.iterrows():
        ax.errorbar(r.x, r.quality, yerr=[[r.quality - r.ci_low], [r.ci_high - r.quality]], fmt="o", ms=9,
                    color=colors[m], ecolor=colors[m], elinewidth=1.5, capsize=0, mec="white", mew=2, zorder=3)
        ax.annotate(m, (r.x, r.quality), xytext=(8, 6), textcoords="offset points", color=TEXT, fontsize=9)
    front = s.loc[pareto_front(summary)].sort_values("x")
    ax.plot(front.x, front.quality, color=TEXT2, lw=1, ls="--", zorder=2, label="Парето фронт")
    ax.set_xscale("log")
    ax.set_xlabel("Цена за 1000 задачи, USD (лог. скала; безплатните са показани при 0.001)", color=TEXT2)
    ax.set_ylabel("Качество (macro средно по категории)", color=TEXT2)
    ax.set_title("Качество срещу цена (вертикалните черти са 95% bootstrap CI)", color=TEXT, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT2)
    _style(ax)
    return ax


def plot_categories(summary: pd.DataFrame, ax=None, colors=None):
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(9, 4.5))[1]
    colors = colors or color_map(summary.index)
    cats = [c for c in CATEGORIES if f"q_{c}" in summary]
    w = 0.8 / len(summary)
    for i, (m, r) in enumerate(summary.iterrows()):
        xs = np.arange(len(cats)) + i * w - 0.4 + w / 2
        ax.bar(xs, [r[f"q_{c}"] for c in cats], width=w * 0.9, color=colors[m], label=m)
    ax.set_xticks(np.arange(len(cats)), cats)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Качество", color=TEXT2)
    ax.set_title("Качество по категория задачи", color=TEXT, loc="left")
    ax.legend(frameon=False, ncol=min(5, len(summary)), labelcolor=TEXT2, loc="lower center", bbox_to_anchor=(0.5, -0.28))
    _style(ax)
    ax.grid(False, axis="x")
    return ax


def plot_latency(df: pd.DataFrame, ax=None, colors=None):
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    models = list(dict.fromkeys(df["model"]))
    colors = colors or color_map(models)
    data = [df[df.model == m]["latency_s"].to_numpy() for m in models]
    kw = dict(tick_labels=models, patch_artist=True, showfliers=True,
              medianprops={"color": TEXT}, flierprops={"markersize": 4, "markeredgecolor": TEXT2})
    try:
        bp = ax.boxplot(data, orientation="horizontal", **kw)   # matplotlib >= 3.10
    except TypeError:
        bp = ax.boxplot(data, vert=False, **kw)
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.75)
        patch.set_edgecolor("white")
    ax.set_xlabel("Време за отговор, s (за Claude вкл. мрежата; Qwen локално на T4)", color=TEXT2)
    ax.set_title("Латентност на заявка", color=TEXT, loc="left")
    _style(ax)
    ax.grid(False, axis="y")
    return ax
