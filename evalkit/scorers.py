"""Оценяване на отговорите. Всеки scorer връща dict с поне ключ "score" в [0, 1].

Правило: където отговорът може да се провери с код (етикет, число, JSON поле), проверяваме
с код – евтино, детерминистично, без пристрастия. LLM-съдия ползваме само за свободен текст.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata

NO_ANSWER_MARKERS = ["няма информация", "не съдържа", "не се споменава", "няма данни", "не е посочен", "не мога да отговоря"]


def norm(s) -> str:
    """Малки букви, без кавички и препинателни знаци, с единични интервали."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"[\"'„“”«»`.,;:!?()\[\]{}–—-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# --- етикет (тоналност) -------------------------------------------------------
def score_label(output: str, expected: str, labels: list[str]) -> dict:
    """Търси кой от позволените етикети е в отговора. Ако има 0 или >1 -> неразпознат (0 точки)."""
    words = set(norm(output).split())
    found = [l for l in labels if l in words]
    pred = found[0] if len(found) == 1 else None
    return {"score": float(pred == expected), "pred": pred, "parse_ok": pred is not None}


# --- число --------------------------------------------------------------------
_NUM = r"-?\d(?:[\d\u00a0 ]*\d)?(?:[.,]\d+)?"   # цяло число, може с интервали за хиляди, и дробна част


def parse_number(s: str) -> float | None:
    s = s.strip().replace(" ", " ")
    if re.fullmatch(r"-?\d{1,3}( \d{3})+([.,]\d+)?", s):   # "72 000" или "1 250,50"
        s = s.replace(" ", "")
    s = s.replace(" ", "")
    if s.count(",") == 1 and s.count(".") == 0:          # българска десетична запетая
        s = s.replace(",", ".")
    elif s.count(",") >= 1 and s.count(".") == 1:        # 1,250.50
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def extract_final_number(output: str) -> float | None:
    """Взима числото след "ОТГОВОР:"; ако го няма – последното число в текста."""
    m = re.findall(r"ОТГОВОР\s*[:：]\s*\**\s*(" + _NUM + ")", output, flags=re.I)
    cands = m or re.findall(_NUM, output)
    return parse_number(cands[-1]) if cands else None


def score_numeric(output: str, expected: float, rel_tol: float = 1e-3, abs_tol: float = 0.006) -> dict:
    pred = extract_final_number(output)
    ok = pred is not None and math.isclose(pred, float(expected), rel_tol=rel_tol, abs_tol=abs_tol)
    return {"score": float(ok), "pred": pred, "parse_ok": pred is not None}


# --- JSON извличане -------------------------------------------------------------
def parse_json_loose(text: str):
    """Опитва json.loads; ако моделът е сложил ```json ... ``` или текст около обекта – изрязва го."""
    t = text.strip()
    try:
        return json.loads(t), True
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0)), False   # валиден, но не "чист" JSON
        except json.JSONDecodeError:
            pass
    return None, False


_ORG_SUFFIX = re.compile(r"\b(оод|ад|еоод|ет|ltd|inc)\b")


def _field_equal(key: str, pred, exp) -> bool:
    if exp is None:
        return pred in (None, "", "null")
    if pred is None:
        return False
    if key == "amount":
        p = pred if isinstance(pred, (int, float)) else parse_number(str(pred))
        return p is not None and math.isclose(float(p), float(exp), abs_tol=0.005)
    if key == "currency":
        alias = {"лв": "BGN", "лева": "BGN", "€": "EUR", "евро": "EUR", "$": "USD", "долара": "USD"}
        p = str(pred).strip()
        return alias.get(p.lower(), p).upper() == exp
    a, b = norm(pred), norm(exp)
    if key == "organization":
        a, b = _ORG_SUFFIX.sub("", a).strip(), _ORG_SUFFIX.sub("", b).strip()
    if key == "person":   # "инж. Георги Иванов" == "Георги Иванов"
        return a == b or a.endswith(" " + b) or b.endswith(" " + a)
    return a == b


def score_json_fields(output: str, expected: dict) -> dict:
    """Дял на вярно извлечените полета (field accuracy) + дали JSON-ът е валиден."""
    data, clean = parse_json_loose(output)
    if not isinstance(data, dict):
        return {"score": 0.0, "parse_ok": False, "clean_json": False, "wrong_fields": list(expected)}
    wrong = [k for k, v in expected.items() if not _field_equal(k, data.get(k), v)]
    return {"score": 1 - len(wrong) / len(expected), "parse_ok": True, "clean_json": clean, "wrong_fields": wrong}


# --- QA: евтина проверка с ключови думи --------------------------------------------
def says_no_answer(output: str) -> bool:
    o = norm(output)
    return any(m in o for m in NO_ANSWER_MARKERS)


def score_qa_keywords(output: str, expected: str, keywords: list[list[str]]) -> dict:
    """keywords е списък от групи синоними; група е "покрита", ако поне един синоним е в отговора.

    За въпроси без отговор (expected == "NO_ANSWER") точка има само ако моделът откаже.
    Това е грубо – затова за QA ползваме и LLM-съдия и сравняваме двете оценки.
    """
    if expected == "NO_ANSWER":
        ok = says_no_answer(output)
        return {"score": float(ok), "parse_ok": True, "abstained": ok}
    o = norm(output)
    hit = [any(norm(k) in o for k in group) for group in keywords]
    return {"score": sum(hit) / len(hit) if hit else 0.0, "parse_ok": True, "abstained": says_no_answer(output)}


def score_task(task: dict, output: str) -> dict:
    s = task["scorer"]
    if s == "label":
        return score_label(output, task["expected"], task["labels"])
    if s == "numeric":
        return score_numeric(output, task["expected"])
    if s == "json_fields":
        return score_json_fields(output, task["expected"])
    if s == "qa":
        return score_qa_keywords(output, task["expected"], task.get("keywords", []))
    raise ValueError(f"Непознат scorer: {s}")
