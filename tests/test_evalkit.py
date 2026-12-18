"""Тестове без API ключ и без интернет.

Claude заявките минават през ИСТИНСКОТО anthropic SDK, но с подменен HTTP транспорт
(httpx2.MockTransport): виждаме точно какво JSON тяло би отишло към API-то и връщаме
отговор, който ние сме написали. Реалното качество на моделите НЕ се тества тук.
"""
import json
import sys
from pathlib import Path

import anthropic
import httpx2
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evalkit import analysis  # noqa: E402
from evalkit.judge import ClaudeJudge, judge_prompt  # noqa: E402
from evalkit.models import ClaudeBackend, MockBackend, ModelSpec, cost_usd  # noqa: E402
from evalkit.runner import estimate_cost, load_results, load_tasks, run_eval  # noqa: E402
from evalkit.scorers import extract_final_number, parse_number, score_json_fields, score_label, score_qa_keywords, score_task  # noqa: E402

TASKS = load_tasks(ROOT / "data" / "tasks.jsonl")
BY_ID = {t["id"]: t for t in TASKS}


# ----------------------------------------------------------------------------- fake API
def api_message(text, stop_reason="end_turn", model="claude-opus-5-5", inp=500, out=120):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": text}],
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": inp, "output_tokens": out, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}


class FakeAPI:
    def __init__(self, responder):
        self.responder, self.requests = responder, []

    def _handle(self, req):
        body = json.loads(req.content)
        self.requests.append(body)
        status, payload = self.responder(body)
        return httpx2.Response(status, json=payload)

    def client(self):
        return anthropic.Anthropic(api_key="test", base_url="http://fake.local", max_retries=0,
                                   http_client=httpx2.Client(transport=httpx2.MockTransport(self._handle)))


# ----------------------------------------------------------------------------- данни
def test_tasks_file_is_valid():
    assert len(TASKS) == 36
    assert len({t["id"] for t in TASKS}) == len(TASKS)
    assert {t["category"] for t in TASKS} == {"sentiment", "extraction", "qa", "reasoning"}
    for t in TASKS:
        if t["scorer"] == "json_fields":
            assert set(t["expected"]) == set(t["json_schema"]["required"])
        if t["scorer"] == "qa":
            assert "<откъс>" in t["prompt"] and len(t["prompt"]) > 200


def test_reference_answers_score_full_marks():
    """Ако подадем самия очакван отговор, всеки scorer трябва да даде 1.0 (проверява и данните, и scorer-ите)."""
    for t in TASKS:
        if t["scorer"] == "label":
            out = t["expected"]
        elif t["scorer"] == "numeric":
            out = f"...\nОТГОВОР: {t['expected']}"
        elif t["scorer"] == "json_fields":
            out = json.dumps(t["expected"], ensure_ascii=False)
        else:
            out = "НЯМА ИНФОРМАЦИЯ" if t["expected"] == "NO_ANSWER" else t["expected"]
        assert score_task(t, out)["score"] == 1.0, t["id"]


# ----------------------------------------------------------------------------- scorers
@pytest.mark.parametrize("s,v", [("72 000", 72000), ("1 250,50", 1250.5), ("0,4", 0.4), ("1,250.50", 1250.5), ("896", 896)])
def test_parse_number(s, v):
    assert parse_number(s) == pytest.approx(v)


def test_extract_final_number_prefers_answer_line():
    assert extract_final_number("3 часа и 40 мин = 220 мин\nОТГОВОР: 1,28") == pytest.approx(1.28)
    assert extract_final_number("Значи общо 450 минути.") == 450
    assert extract_final_number("**ОТГОВОР:** 72 000") == 72000
    assert extract_final_number("няма число") is None


def test_label_ambiguous_answer_gets_zero():
    labels = ["positive", "negative", "mixed"]
    assert score_label("Positive.", "positive", labels)["score"] == 1
    assert score_label("Не е positive, а negative", "negative", labels)["parse_ok"] is False


def test_json_fields_partial_and_fenced():
    exp = BY_ID["extract_02"]["expected"]
    out = "```json\n" + json.dumps({**exp, "person": "инж. Георги Иванов", "currency": "лв", "date": "2026-15-01"}, ensure_ascii=False) + "\n```"
    r = score_json_fields(out, exp)
    assert r["parse_ok"] and not r["clean_json"]
    assert r["wrong_fields"] == ["date"]
    assert r["score"] == pytest.approx(5 / 6)
    assert score_json_fields("не е json", exp)["score"] == 0


def test_qa_keywords_and_abstention():
    t = BY_ID["qa_06"]
    assert score_qa_keywords("Има forget, input и output порти.", t["expected"], t["keywords"])["score"] == 1
    assert score_qa_keywords("Има forget порта.", t["expected"], t["keywords"])["score"] == pytest.approx(1 / 3)
    assert score_qa_keywords("GPT-4 има 1.8 трилиона параметъра.", "NO_ANSWER", [])["score"] == 0
    assert score_qa_keywords("Откъсът не съдържа тази информация.", "NO_ANSWER", [])["score"] == 1


# ----------------------------------------------------------------------------- cost
def test_cost_math():
    assert cost_usd("claude-opus-5-5", 50_000, 10_000) == pytest.approx(0.4)
    assert cost_usd("claude-haiku-5-5", 100_000, 0) == pytest.approx(0.01)
    assert cost_usd("claude-haiku-5-5", 200_000, 0) == pytest.approx(0.10)   # над 100K -> 0.50/MTok
    assert cost_usd("Qwen/Qwen2.5-3B-Instruct", 0, 0, gpu_seconds=3600, gpu_usd_per_hour=0.35) == pytest.approx(0.35)


def test_estimate_cost_orders_models():
    specs = [ModelSpec("h", "anthropic", "claude-haiku-5-5", effort="medium"),
             ModelSpec("o", "anthropic", "claude-opus-5-5", effort="medium")]
    est = estimate_cost(TASKS, specs, repeats=3)
    assert 0 < est["h"] < est["o"] and est["TOTAL"] == pytest.approx(est["h"] + est["o"], abs=1e-3)


# ----------------------------------------------------------------------------- Claude backend
def test_claude_request_shape_and_usage():
    api = FakeAPI(lambda body: (200, api_message('{"person": null}', inp=1000, out=200)))
    be = ClaudeBackend(ModelSpec("opus", "anthropic", "claude-opus-5-5", effort="low"), client=api.client())
    t = BY_ID["extract_01"]
    g = be.generate(t["prompt"], t["json_schema"])
    body = api.requests[0]
    assert body["model"] == "claude-opus-5-5"
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    for banned in ("temperature", "top_p", "top_k", "thinking", "fallbacks"):
        assert banned not in body
    assert g.text == '{"person": null}'          # thinking блокът е пропуснат
    assert g.json_mode == "structured"
    assert g.cost_usd == pytest.approx((1000 * 4 + 200 * 20) / 1e6)


def test_claude_without_structured_outputs_and_plain_task():
    api = FakeAPI(lambda body: (200, api_message("positive", model="claude-haiku-5-5")))
    be = ClaudeBackend(ModelSpec("h", "anthropic", "claude-haiku-5-5", effort="medium", structured_outputs=False), client=api.client())
    g = be.generate("x", {"type": "object"})
    assert "format" not in api.requests[0]["output_config"] and g.json_mode == "prompt"


def test_refusal_and_http_error_are_recorded_not_raised():
    api = FakeAPI(lambda body: (200, api_message("", stop_reason="refusal")))
    g = ClaudeBackend(ModelSpec("o", "anthropic", "claude-opus-5-5"), client=api.client()).generate("x")
    assert g.error == "refusal"
    api2 = FakeAPI(lambda body: (529, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}))
    g2 = ClaudeBackend(ModelSpec("o", "anthropic", "claude-opus-5-5"), client=api2.client()).generate("x")
    assert g2.error.startswith("http_529")


# ----------------------------------------------------------------------------- judge
def test_judge_prompt_and_parsing():
    t = BY_ID["qa_07"]
    p = judge_prompt(t, "Заради softmax.")
    assert t["expected"] in p and "Заради softmax." in p and p.count("<откъс>") == 1
    api = FakeAPI(lambda body: (200, api_message(json.dumps({"reasoning": "ок", "score": 4}))))
    j = ClaudeJudge(client=api.client())(t, "Заради softmax.")
    assert j["judge_score"] == 0.75 and j["judge_raw"] == 4
    assert api.requests[0]["output_config"]["format"]["schema"]["properties"]["score"]["enum"] == [1, 2, 3, 4, 5]


# ----------------------------------------------------------------------------- runner
def perfect(prompt, schema):
    t = next(t for t in TASKS if t["prompt"] == prompt)
    if t["scorer"] == "json_fields":
        return json.dumps(t["expected"], ensure_ascii=False)
    if t["scorer"] == "numeric":
        return f"ОТГОВОР: {t['expected']}"
    if t["scorer"] == "qa":
        return "НЯМА ИНФОРМАЦИЯ" if t["expected"] == "NO_ANSWER" else t["expected"]
    return t["expected"]


def lazy(prompt, schema):
    return "positive"


def mock(name, fn, price_as):
    return MockBackend(ModelSpec(name, "mock", "mock", extra={"price_as": price_as}), fn)


def test_run_eval_resume_and_budget(tmp_path):
    out = tmp_path / "r.jsonl"
    backends = {"good": mock("good", perfect, "claude-opus-5-5"), "bad": mock("bad", lazy, "claude-haiku-5-5")}
    rows = run_eval(TASKS, backends, out, repeats=2, workers=4, progress=False)
    assert len(rows) == 2 * 2 * len(TASKS)
    # второ пускане -> нищо ново (кешът работи)
    calls = []
    backends["good"].answer_fn = lambda p, s: calls.append(1) or perfect(p, s)
    run_eval(TASKS, backends, out, repeats=2, progress=False)
    assert calls == []
    # бюджет: спира рано
    out2 = tmp_path / "b.jsonl"
    run_eval(TASKS, {"good": mock("good", perfect, "claude-opus-5-5")}, out2, repeats=3, workers=1, budget_usd=0.01, progress=False)
    assert 0 < len(load_results(out2)) < 3 * len(TASKS)


def test_analysis_end_to_end(tmp_path):
    out = tmp_path / "r.jsonl"
    backends = {"good": mock("good", perfect, "claude-opus-5-5"), "bad": mock("bad", lazy, "claude-haiku-5-5"),
                "free": mock("free", lazy, "")}
    rows = run_eval(TASKS, backends, out, repeats=2, progress=False)
    df = analysis.to_frame(rows)
    s = analysis.summarize(df, n_boot=200)
    assert s.loc["good", "quality"] == 1.0 and s.loc["good", "ci_low"] == 1.0
    assert s.loc["bad", "quality"] < 0.3
    assert s.loc["good", "consistency"] == 1.0 and s.loc["good", "run_std"] == 0
    assert s.loc["free", "usd_per_1k_tasks"] == 0
    # "bad" и "free" имат еднакво качество, но "free" е по-евтин -> "bad" е доминиран
    assert set(analysis.pareto_front(s)) == {"good", "free"}
    d = analysis.paired_diff(df, "good", "bad", n=500)
    assert d["mean_diff"] > 0.5 and d["p_a_better"] == 1.0


def test_judge_agreement_metrics():
    a = pd.DataFrame({"model": ["m"] * 4, "task_id": list("abcd"), "repeat": 0, "judge_raw": [5, 4, 1, 3]})
    b = a.assign(judge_raw=[5, 3, 1, 1])
    r = analysis.judge_agreement(a, b)
    assert r["n"] == 4 and r["exact"] == 0.5 and r["within_1"] == 0.75


def test_plots_render(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    rows = run_eval(TASKS, {"good": mock("good", perfect, "claude-opus-5-5"), "bad": mock("bad", lazy, "claude-haiku-5-5")},
                    tmp_path / "r.jsonl", repeats=2, progress=False)
    df = analysis.to_frame(rows)
    s = analysis.summarize(df, n_boot=100)
    for fn, arg in ((analysis.plot_pareto, s), (analysis.plot_categories, s), (analysis.plot_latency, df)):
        ax = fn(arg)
        ax.figure.savefig(tmp_path / f"{fn.__name__}.png")
