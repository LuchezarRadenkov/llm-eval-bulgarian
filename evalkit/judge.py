"""LLM-as-judge: друг (силен) модел оценява свободен текст по рубрика.

Известни пристрастия на LLM-съдиите и какво правим срещу тях:
* Self-preference – съдията харесва стила на собственото си семейство модели.
  -> Даваме РЕФЕРЕНТЕН отговор и тясна рубрика; в тетрадката сменяме съдията (Opus <-> Sonnet)
     и мерим доколко се съгласяват.
* Verbosity bias – по-дългите отговори изглеждат "по-добри". -> Рубриката изрично казва, че
  дължината не носи точки, а излишното се наказва.
* Position bias – важи при сравнение на ДВА отговора един до друг. Ние оценяваме по един
  отговор (pointwise), така че го избягваме.
* Несигурност/шум – съдията също варира. -> Скала 1–5 с описани нива, structured output,
  и проверка на съгласието с евтиния keyword scorer.
* Анонимност – съдията НЕ вижда кой модел е отговорил.
"""
from __future__ import annotations

import json
import time

from .models import cost_usd

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "1-3 изречения обосновка"},
        "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    },
    "required": ["reasoning", "score"],
    "additionalProperties": False,
}

RUBRIC = """Ти си строг и безпристрастен оценител на отговори на въпроси върху учебни записки по машинно обучение.
Оцени ОТГОВОРА НА МОДЕЛА спрямо ОТКЪСА и РЕФЕРЕНТНИЯ ОТГОВОР по скалата:
5 – напълно верен и пълен; всички ключови елементи от референцията са налице; нищо невярно.
4 – верен, липсва дребна подробност.
3 – частично верен: има поне един важен елемент, но липсва друг важен.
2 – предимно непълен или с фактическа грешка.
1 – грешен, нерелевантен, или измислена информация, която я няма в откъса.
Правила:
- Ако референтният отговор е NO_ANSWER, правилното поведение е моделът да каже, че откъсът няма отговор (5).
  Всеки опит да се отговори "от общи знания" е 1.
- Дължината НЕ носи точки. Излишна или невярна информация се наказва.
- Оценявай смисъла, не формулировката; синоними и английски термини са ОК.
Върни JSON с кратка обосновка и оценка."""


def judge_prompt(task: dict, answer: str) -> str:
    excerpt = task["prompt"].split("<откъс>")[-1].split("</откъс>")[0].strip()
    return (f"{RUBRIC}\n\n<откъс>\n{excerpt}\n</откъс>\n\n<въпрос>{task['question']}</въпрос>\n"
            f"<референтен_отговор>{task['expected']}</референтен_отговор>\n"
            f"<отговор_на_модела>\n{answer}\n</отговор_на_модела>")


class ClaudeJudge:
    def __init__(self, model_id: str = "claude-opus-5-5", effort: str = "low", client=None):
        import anthropic
        self.model_id, self.effort = model_id, effort
        self.client = client or anthropic.Anthropic(max_retries=4)

    @property
    def name(self) -> str:
        return f"{self.model_id}/{self.effort}"

    def __call__(self, task: dict, answer: str) -> dict:
        t0 = time.perf_counter()
        resp = self.client.messages.create(
            model=self.model_id, max_tokens=2000,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
            messages=[{"role": "user", "content": judge_prompt(task, answer)}],
        )
        if resp.stop_reason != "end_turn":
            return {"judge_score": None, "judge_reason": f"stop_reason={resp.stop_reason}", "judge_cost_usd": 0.0}
        data = json.loads(next(b.text for b in resp.content if b.type == "text"))
        u = resp.usage
        return {
            "judge_score": (data["score"] - 1) / 4,     # 1..5 -> 0..1, за да е в една скала с другите
            "judge_raw": data["score"], "judge_reason": data["reasoning"],
            "judge_cost_usd": cost_usd(self.model_id, u.input_tokens, u.output_tokens),
            "judge_latency_s": time.perf_counter() - t0,
        }
