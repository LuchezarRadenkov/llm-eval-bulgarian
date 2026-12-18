"""Моделите, които сравняваме, техните цени и "backend"-и, които ги викат.

Всеки backend има един метод:  generate(prompt, json_schema=None) -> Generation
Така runner-ът не знае дали отсреща е Claude API, локален Qwen или фалшив модел.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

# -----------------------------------------------------------------------------
# Цени в USD за 1 милион токена (Claude API, първа страна).
# ВЗЕТИ СА ОТ ДОКУМЕНТАЦИЯТА КЪМ 2026-11. Цените се менят -> провери
# https://platform.claude.com/docs/en/about-claude/pricing преди да публикуваш числа.
# Haiku 5.5: цената е за prompt до 100K токена (над това 0.50 / 2.50) – нашите са малки.
# -----------------------------------------------------------------------------
PRICES_USD_PER_MTOK: dict[str, dict[str, float]] = {
    "claude-opus-5-5":   {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-haiku-5-5":  {"input": 0.10, "output": 0.50, "cache_read": 0.01},  # cache_read: предположение (10% от input)
}
HAIKU_LONG_PROMPT = {"threshold": 100_000, "input": 0.50, "output": 2.50}


def cost_usd(model_id: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0,
             gpu_seconds: float = 0.0, gpu_usd_per_hour: float = 0.0) -> float:
    """Цена на една заявка. За локални модели: време на GPU × цена на час (0 за безплатен Colab)."""
    if model_id not in PRICES_USD_PER_MTOK:
        return gpu_seconds / 3600 * gpu_usd_per_hour
    p = dict(PRICES_USD_PER_MTOK[model_id])
    if model_id == "claude-haiku-5-5" and input_tokens + cache_read_tokens > HAIKU_LONG_PROMPT["threshold"]:
        p["input"], p["output"] = HAIKU_LONG_PROMPT["input"], HAIKU_LONG_PROMPT["output"]
    return (input_tokens * p["input"] + output_tokens * p["output"] + cache_read_tokens * p["cache_read"]) / 1e6


@dataclass
class Generation:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0          # при Claude включва и thinking токените (плащат се като изход)
    cache_read_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    stop_reason: str | None = None
    served_model: str | None = None
    error: str | None = None
    json_mode: str = "prompt"      # "structured" = гарантиран JSON от API-то, "prompt" = само молба в prompt-а


@dataclass
class ModelSpec:
    """Една "конфигурация" за сравнение: модел + настройки. Opus low и Opus medium са две конфигурации."""
    name: str                       # кратко име за таблиците, напр. "opus-5.5/low"
    provider: str                   # "anthropic" | "hf" | "mock"
    model_id: str
    effort: str | None = None       # low / medium / high / xhigh / max (само Claude)
    max_tokens: int = 4000          # таван на изхода (вкл. thinking). Задачите ни са къси.
    structured_outputs: bool = True  # да ползваме ли output_config.format за JSON задачите
    extra: dict = field(default_factory=dict)


# Конфигурациите по подразбиране. Предположение: low effort е достатъчен за тези
# кратки задачи; opus/medium е там, за да видим дали повече мислене плаща.
DEFAULT_SPECS = [
    ModelSpec("haiku-5.5/medium", "anthropic", "claude-haiku-5-5", effort="medium"),
    ModelSpec("sonnet-5.5/low", "anthropic", "claude-sonnet-5-5", effort="low"),
    ModelSpec("opus-5.5/low", "anthropic", "claude-opus-5-5", effort="low"),
    ModelSpec("opus-5.5/medium", "anthropic", "claude-opus-5-5", effort="medium"),
]
QWEN_SPEC = ModelSpec("qwen2.5-3b (T4)", "hf", "Qwen/Qwen2.5-3B-Instruct", max_tokens=512, structured_outputs=False,
                      extra={"gpu_usd_per_hour": 0.0})


class ClaudeBackend:
    """Claude през официалното SDK.

    Съзнателни решения за ЧЕСТНО сравнение:
    * Без server-side `fallbacks`: ако модел откаже (stop_reason="refusal"), искаме да го видим като
      провал на ТОЗИ модел, а не тихо да мерим друг модел. (В продукция бихме ги включили.)
    * Без temperature: махнат е за тези модели (400). Затова повторенията мерят реалната вариация.
    * Thinking не може да се изключи на Opus 5.5 -> контролираме го с effort; thinking токените
      влизат в output_tokens и в цената.
    """

    def __init__(self, spec: ModelSpec, client=None):
        import anthropic
        self.spec = spec
        self.client = client or anthropic.Anthropic(max_retries=4)

    def generate(self, prompt: str, json_schema: dict | None = None) -> Generation:
        import anthropic
        output_config: dict = {}
        if self.spec.effort:
            output_config["effort"] = self.spec.effort
        mode = "prompt"
        if json_schema is not None and self.spec.structured_outputs:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
            mode = "structured"
        kwargs = dict(model=self.spec.model_id, max_tokens=self.spec.max_tokens,
                      messages=[{"role": "user", "content": prompt}])
        if output_config:
            kwargs["output_config"] = output_config
        t0 = time.perf_counter()
        try:
            resp = self.client.messages.create(**kwargs)
        except anthropic.RateLimitError as e:   # SDK вече е опитал отново max_retries пъти
            return Generation("", latency_s=time.perf_counter() - t0, error=f"rate_limit: {e}", json_mode=mode)
        except anthropic.APIStatusError as e:
            return Generation("", latency_s=time.perf_counter() - t0, error=f"http_{e.status_code}: {e}", json_mode=mode)
        except anthropic.APIConnectionError as e:
            return Generation("", latency_s=time.perf_counter() - t0, error=f"connection: {e}", json_mode=mode)
        latency = time.perf_counter() - t0
        text = "".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        return Generation(
            text=text, input_tokens=u.input_tokens, output_tokens=u.output_tokens, cache_read_tokens=cache_read,
            latency_s=latency, cost_usd=cost_usd(self.spec.model_id, u.input_tokens, u.output_tokens, cache_read),
            stop_reason=resp.stop_reason, served_model=resp.model, json_mode=mode,
            error="refusal" if resp.stop_reason == "refusal" else None,
        )


class HFBackend:
    """Локален отворен модел с transformers (за Colab с T4). Greedy decoding -> детерминистичен.

    Тук няма structured outputs: JSON-ът зависи само от prompt-а, затова мерим и колко често е валиден.
    Цената е 0 в безплатен Colab; задай extra["gpu_usd_per_hour"], за да сметнеш "ако плащах GPU".
    """

    def __init__(self, spec: ModelSpec):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.spec = spec
        self.tok = AutoTokenizer.from_pretrained(spec.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.model_id, dtype=torch.float16 if torch.cuda.is_available() else torch.float32, device_map="auto")
        self.model.eval()

    def generate(self, prompt: str, json_schema: dict | None = None) -> Generation:
        import torch
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.model.device)
        n_in = ids["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.spec.max_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        new = out[0, n_in:]
        return Generation(
            text=self.tok.decode(new, skip_special_tokens=True), input_tokens=n_in, output_tokens=int(new.shape[0]),
            latency_s=latency, cost_usd=cost_usd(self.spec.model_id, 0, 0, gpu_seconds=latency,
                                                 gpu_usd_per_hour=self.spec.extra.get("gpu_usd_per_hour", 0.0)),
            stop_reason="end_turn", served_model=self.spec.model_id, json_mode="prompt",
        )


class MockBackend:
    """Фалшив модел за "суха" проба на целия pipeline без ключ и без пари.

    answer_fn(prompt, json_schema) -> str. Числата от него НЕ са резултати.
    """

    def __init__(self, spec: ModelSpec, answer_fn, latency_s: float = 0.0, tokens_out: int = 20):
        self.spec, self.answer_fn, self.latency_s, self.tokens_out = spec, answer_fn, latency_s, tokens_out

    def generate(self, prompt: str, json_schema: dict | None = None) -> Generation:
        if self.latency_s:
            time.sleep(self.latency_s)
        text = self.answer_fn(prompt, json_schema)
        n_in = len(prompt) // 3
        return Generation(text=text, input_tokens=n_in, output_tokens=self.tokens_out, latency_s=self.latency_s,
                          cost_usd=cost_usd(self.spec.extra.get("price_as", ""), n_in, self.tokens_out),
                          stop_reason="end_turn", served_model="mock", json_mode="prompt")


def make_backend(spec: ModelSpec, client=None):
    if spec.provider == "anthropic":
        return ClaudeBackend(spec, client=client)
    if spec.provider == "hf":
        return HFBackend(spec)
    raise ValueError(f"Непознат provider: {spec.provider} (за mock създай MockBackend директно)")
