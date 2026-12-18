"""Генерира llm_eval.ipynb от .py файловете и данните (един източник на истината).

    python build_notebook.py

Модулите и задачите се вграждат с %%writefile, така че тетрадката е самостоятелна в Colab.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


def writefile(rel):
    code(f"%%writefile {rel}\n" + (ROOT / rel).read_text(encoding="utf-8").rstrip("\n"))


# =============================================================================
md("""
# ⚖️ Кой LLM да избера? Оценка по качество, цена и скорост

**Портфолио проект.** Сравняваме няколко езикови модела върху **наши собствени задачи на български** и отговаряме на въпроса, който всеки AI инженер получава в работата: *„Кой модел да ползваме за това и колко ще ни струва?“*

| Модел (конфигурация) | Какво е |
|---|---|
| Claude Haiku 5.5, effort medium | най-евтиният Claude |
| Claude Sonnet 5.5, effort low | среден клас |
| Claude Opus 5.5, effort low и medium | най-силният Opus; две нива на „мислене“ |
| Qwen2.5-3B-Instruct (по желание) | безплатен отворен модел на Colab T4 |

**Какво ще научиш (и какво питат на интервю):**
1. Защо публичните класации не стигат и как се прави **собствен eval set**
2. Как се оценява автоматично: **точно съвпадение, числа, JSON полета** и кога е нужен **LLM-as-judge**
3. **Пристрастията на LLM-съдиите** и как се проверява дали съдията е надежден
4. Как се смята **цена на заявка** от токените (и защо „мисленето“ се плаща)
5. **Латентност** p50/p95, **вариация** между повторения, **bootstrap доверителни интервали**, сдвоено сравнение
6. **Парето фронт** качество срещу цена: кои модели изобщо си струва да се обмислят

> ⚠️ **Предположения, които проверяваш:** цените са от документацията към 2026-11 (виж `PRICES_USD_PER_MTOK`); наборът е малък (36 задачи), така че разликите под ~5–10 точки обикновено НЕ са значими – затова смятаме доверителни интервали.

**Цена на пълния run:** ~3–6 USD (4 Claude конфигурации × 36 задачи × 3 повторения + съдия). Има бюджетен таван и кеш, така че прекъснат run продължава безплатно.
""")

md("""
## 1. Защо собствен eval, а не класация?

* **Публичните benchmark-и** (MMLU, GPQA, …) мерят общи умения, обикновено на английски, и често са „изтекли“ в обучаващите данни (*contamination*).
* **Твоята задача е различна**: български текст, твоят формат на изхода, твоите граници на цена и време.
* „Пробвах 5 въпроса и ми хареса“ (*vibe check*) не е измерване: няма как да видиш дали промяна в prompt-а е подобрила нещата, или си извадил късмет.

**Eval set** = фиксиран набор входове + очаквани отговори + автоматична оценка. Пускаш го при всяка промяна на модел, prompt или настройки, точно както unit тестове.

Нашият набор (36 задачи, 4 категории, всяка тежи еднакво в общата оценка):

| Категория | Брой | Пример | Как оценяваме |
|---|---|---|---|
| `sentiment` | 10 | ревю → positive / negative / mixed (вкл. сарказъм, двойно отрицание) | точен етикет |
| `extraction` | 8 | текст → JSON с име, фирма, град, дата, сума, валута | дял верни полета + валиден ли е JSON |
| `qa` | 10 | въпрос върху откъс от записките ти от курса (2 без отговор в откъса!) | LLM-съдия по рубрика (+ ключови думи като проверка) |
| `reasoning` | 8 | текстови задачи с число (параметри на Conv2D, цена на токени, време) | число с толеранс |
""")

md("## 2. Инсталация и код")
code("""
!pip -q install "anthropic>=2.20" pandas matplotlib
import os, sys
os.makedirs("evalkit", exist_ok=True); os.makedirs("data", exist_ok=True); os.makedirs("results", exist_ok=True)
""")
md("Кодът е в отделни модули (същите файлове са в репото с тестове). Клетките по-долу само ги записват на диска.")
for f in ["evalkit/__init__.py", "evalkit/models.py", "evalkit/scorers.py", "evalkit/judge.py", "evalkit/runner.py", "evalkit/analysis.py", "data/tasks.jsonl"]:
    writefile(f)

code("""
import json, importlib
import pandas as pd
import matplotlib.pyplot as plt
import evalkit
from evalkit import *
from evalkit import analysis
from evalkit.judge import ClaudeJudge, judge_prompt
from evalkit.scorers import score_task
pd.set_option("display.max_colwidth", 120)

tasks = load_tasks("data/tasks.jsonl")
print(len(tasks), "задачи")
pd.DataFrame(tasks)["category"].value_counts()
""")

md("""
## 3. API ключ

Ключът се чете от **Colab Secrets** (иконката 🔑 вляво → `ANTHROPIC_API_KEY`), никога не се пише в кода. Ако го няма, тетрадката пак работи в режим „суха проба“ с фалшив модел.
""")
code("""
try:
    from google.colab import userdata
    os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")
except Exception as e:
    print("Няма ключ от Colab Secrets:", type(e).__name__)
HAS_KEY = bool(os.environ.get("ANTHROPIC_API_KEY"))
print("Ключ:", "✅" if HAS_KEY else "❌ (само суха проба)")
""")

md("""
## 4. Оценяване с код: етикети, числа, JSON

**Правило №1 на evals:** ако отговорът може да се провери с код, проверявай с код. Детерминистично е, безплатно е и няма пристрастия. LLM-съдия ползваме само там, където „верен отговор“ може да се каже по много начини.

Подробности, които правят разликата:
* **Етикет:** ако моделът напише и `positive`, и `negative`, не познаваме кое „е имал предвид“ → 0 точки.
* **Число:** взимаме числото след `ОТГОВОР:`, разбираме `72 000`, `1 250,50` (българска запетая) и `1,250.50`.
* **JSON:** точки за **всяко поле** (частичен кредит) + отделно мерим дали JSON-ът изобщо е валиден. Нормализираме „инж. Георги Иванов“ = „Георги Иванов“, „лв“ = `BGN`, „ООД“ се пренебрегва.
""")
code("""
t = next(t for t in tasks if t["id"] == "extract_02")
print(t["prompt"], "\\n")
fake_answer = '```json\\n{"person": "инж. Георги Иванов", "organization": "ТехноСофт", "city": "София", "date": "2026-01-15", "amount": "980", "currency": "лв"}\\n```'
score_task(t, fake_answer)
""")
code("""
m = next(t for t in tasks if t["id"] == "math_04")
print(m["prompt"])
for out in ["32·(3·3·3)+32 = 896\\nОТГОВОР: 896", "Параметрите са 864.", "ОТГОВОР: 864"]:
    print(repr(out[:30]), "->", score_task(m, out))
""")

md("""
## 5. Моделите, цените и защо „мисленето“ струва пари

Цена на заявка = `входни_токени × цена_вход + изходни_токени × цена_изход` (цените са за 1 милион токена).

| Модел | вход $/MTok | изход $/MTok |
|---|---|---|
| Claude Opus 5.5 | 4.00 | 20.00 |
| Claude Sonnet 5.5 | 2.00 | 10.00 |
| Claude Haiku 5.5 | 0.10 | 0.50 |
| Qwen2.5-3B на безплатен Colab | 0 | 0 (но плащаш с време и GPU) |

**Важни детайли:**
* Съвременните Claude модели **мислят преди да отговорят** (adaptive thinking). Тези токени не ги виждаш, но **влизат в `output_tokens` и се плащат**. На Opus 5.5 мисленето не може да се изключи; контролираш го с **`effort`** (`low` … `max`). Затова сравняваме Opus `low` срещу `medium`: струва ли си повече мислене за тези задачи?
* **Изходът е 5× по-скъп от входа**, така че многословен модел може да излезе по-скъп от „по-скъп“, но кратък модел. Затова мерим **цена на задача**, не само цена на токен.
* **Structured outputs:** за JSON задачите Claude получава `output_config.format` (JSON schema) → API-то гарантира валиден JSON. Qwen няма това и разчита само на prompt-а. Това е реална продуктова разлика и я мерим (`json_valid`).
* **Без `fallbacks`:** в продукция бихме включили автоматичен fallback при отказ (`stop_reason="refusal"`), но в eval искаме да видим отказа като резултат на ТОЗИ модел.
* **Без `temperature`:** за тези модели параметърът е премахнат, така че повторенията мерят реалната вариация, която потребителите ще видят.
""")
code("""
specs = list(DEFAULT_SPECS)
REPEATS = 3
BUDGET_USD = 8.0          # твърд таван за целия run (вкл. съдията)
pd.DataFrame([{"config": s.name, "model_id": s.model_id, "effort": s.effort} for s in specs])
""")
code("""
# Груба оценка ПРЕДИ да харчиш (предположения: ~3 знака/токен, изход според effort)
est = estimate_cost(tasks, specs, REPEATS)
print(json.dumps(est, indent=1))
print("+ съдия (Opus low) за QA: ~", round(10 * len(specs) * REPEATS * cost_usd("claude-opus-5-5", 1500, 400), 2), "USD")
""")
md("""
По-точна оценка на входа: `client.messages.count_tokens(model=..., messages=[...])` връща точния брой входни токени безплатно. Изходът (вкл. мисленето) не може да се знае предварително, затова бюджетният таван е задължителен.
""")

md("""
## 6. Суха проба (без ключ, без пари)

Преди да харчиш, пусни целия pipeline с **фалшиви модели**, за да хванеш бъгове в кода. Числата тук НЕ са резултати.
""")
code("""
import random
def fake_model(p_correct, seed):
    rng = random.Random(seed)
    by_prompt = {t["prompt"]: t for t in tasks}
    def answer(prompt, schema):
        t = by_prompt[prompt]
        if rng.random() > p_correct: return "не знам"
        if t["scorer"] == "json_fields": return json.dumps(t["expected"], ensure_ascii=False)
        if t["scorer"] == "numeric": return f"ОТГОВОР: {t['expected']}"
        if t["scorer"] == "qa": return "НЯМА ИНФОРМАЦИЯ" if t["expected"] == "NO_ANSWER" else t["expected"]
        return t["expected"]
    return answer

mock_backends = {name: MockBackend(ModelSpec(name, "mock", "mock", extra={"price_as": price}), fake_model(p, i), tokens_out=300)
                 for i, (name, p, price) in enumerate([("fake-cheap", 0.6, "claude-haiku-5-5"), ("fake-strong", 0.9, "claude-opus-5-5")])}
mock_rows = run_eval(tasks, mock_backends, "results/mock.jsonl", repeats=2)
analysis.summarize(analysis.to_frame(mock_rows), n_boot=300).round(3)
""")

md("""
## 7. Истинският run: Claude модели + LLM-съдия

* Всеки ред се записва в `results/results.jsonl` **веднага** → ако Colab прекъсне, пускаш клетката пак и продължава.
* 4 нишки паралелно (заявките чакат мрежата, не процесора). При rate limit SDK-то само опитва отново.
* Съдията (Opus 5.5, effort low) оценява само QA отговорите. Не вижда кой модел е отговорил.
""")
code("""
RESULTS = "results/results.jsonl"
if HAS_KEY:
    backends = {s.name: make_backend(s) for s in specs}
    judge = ClaudeJudge("claude-opus-5-5", effort="low")
    rows = run_eval(tasks, backends, RESULTS, repeats=REPEATS, budget_usd=BUDGET_USD, workers=4, judge=judge)
else:
    rows = mock_rows
    print("Няма ключ -> продължаваме с фалшивите резултати, за да видиш графиките.")
""")

md("""
### 7б. (По желание) Отворен модел локално: Qwen2.5-3B на T4

*Runtime → Change runtime type → T4 GPU*. Модел с 3 млрд. параметъра в fp16 заема ~6 GB VRAM. Greedy decoding → детерминистичен (затова при него вариацията ще е 0). Цената е 0 в безплатния Colab; сложи `gpu_usd_per_hour`, ако искаш да сметнеш „ако плащах GPU в облака“.

Латентността НЕ е съпоставима 1:1: Claude включва мрежата, а Qwen работи на една слаба GPU без batching.
""")
code("""
RUN_QWEN = False   # смени на True при T4 runtime
if RUN_QWEN:
    !pip -q install "transformers>=5" accelerate
    qwen = make_backend(QWEN_SPEC)
    judge = ClaudeJudge("claude-opus-5-5", effort="low") if HAS_KEY else None
    run_eval(tasks, {QWEN_SPEC.name: qwen}, RESULTS, repeats=1, workers=1, judge=judge, budget_usd=BUDGET_USD)
    rows = load_results(RESULTS)
""")

md("""
## 8. Резултати

* **quality** = средно по 4-те категории (macro), 0…1.
* **ci_low / ci_high** = 95% **bootstrap** доверителен интервал: тегли задачите с връщане 2000 пъти и гледа как мърда оценката. Отговаря на „колко би се променил резултатът с друг, подобен набор задачи“.
* **run_std** = стандартно отклонение на общата оценка между повторенията (шум от самия модел).
* **consistency** = дял задачи, при които всички повторения дават една и съща оценка.
* **usd_per_1k_tasks**, **latency_p50/p95**, **out_tokens_mean** (вкл. мислене), **json_valid**, **error_rate**.
""")
code("""
df = analysis.to_frame(rows)
summary = analysis.summarize(df)
cols = ["quality", "ci_low", "ci_high", "run_std", "consistency", "q_sentiment", "q_extraction", "q_qa", "q_reasoning",
        "usd_per_1k_tasks", "latency_p50_s", "latency_p95_s", "out_tokens_mean", "json_valid", "error_rate"]
summary[[c for c in cols if c in summary]].round(3)
""")
code("""
colors = analysis.color_map(summary.index)
fig, ax = plt.subplots(figsize=(9, 5.5)); analysis.plot_pareto(summary, ax=ax, colors=colors); plt.tight_layout(); plt.savefig("results/pareto.png", dpi=150); plt.show()
print("На Парето фронта:", analysis.pareto_front(summary))
""")
md("""
**Как се чете Парето графиката:** модел е *доминиран*, ако има друг, който е хем по-евтин (или равен), хем по-добър (или равен). Доминираните модели няма смисъл да се избират **за този тип задачи**. Изборът между моделите НА фронта е бизнес решение: колко качество струва допълнителният долар.
""")
code("""
fig, ax = plt.subplots(figsize=(10, 4.8)); analysis.plot_categories(summary, ax=ax, colors=colors); plt.tight_layout(); plt.savefig("results/categories.png", dpi=150); plt.show()
fig, ax = plt.subplots(figsize=(9, 4)); analysis.plot_latency(df, ax=ax, colors=colors); plt.tight_layout(); plt.savefig("results/latency.png", dpi=150); plt.show()
""")

md("""
## 9. Значима ли е разликата? Сдвоено сравнение

Две припокриващи се CI не значат автоматично „няма разлика“. По-чувствителният тест е **сдвоен**: и двата модела решават **едни и същи** задачи, така че гледаме разликата задача по задача и я bootstrap-ваме.

`p_a_better` близо до 1.0 → A наистина е по-добър; около 0.5 → не можем да ги различим с този набор.
""")
code("""
names = list(summary.index)
pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
pd.DataFrame([analysis.paired_diff(df, a, b) for a, b in pairs]).round(3)
""")

md("""
## 10. Може ли да вярваме на съдията?

LLM-as-judge е мощен, но има известни **пристрастия**:
* **Self-preference:** съдия от същото семейство може да харесва „своя“ стил. Тук съдията е Opus, а кандидатите са Claude → реален риск.
* **Verbosity bias:** по-дългите отговори изглеждат по-добри.
* **Position bias:** при сравнение на два отговора един до друг (ние оценяваме по един, т.е. *pointwise*).
* **Шум:** съдията също не е детерминистичен.

Какво правим: референтен отговор + тясна рубрика 1–5, structured output, скриваме името на модела, а сега **проверяваме съдията** по три начина:
1. Съгласие с евтиния keyword scorer
2. Втори съдия (Sonnet 5.5) върху същите отговори → съгласие между съдии
3. Ръчен преглед на случаите, в които не са съгласни (това е твоята „човешка“ калибровка)
""")
code("""
print("Съдия срещу ключови думи:", analysis.judge_vs_keywords(df))
""")
code("""
RUN_SECOND_JUDGE = HAS_KEY   # ~0.5 USD
if RUN_SECOND_JUDGE:
    j2 = ClaudeJudge("claude-sonnet-5-5", effort="low")
    second = pd.DataFrame(add_judge_scores(RESULTS, tasks, j2, out_path="results/judge_sonnet.jsonl"))
    first = df[(df.category == "qa") & df.judge_raw.notna()][["model", "task_id", "repeat", "judge_raw"]]
    print("Opus съдия срещу Sonnet съдия:", analysis.judge_agreement(first, second))
    # Self-preference проверка: оценява ли Opus съдията Opus отговорите по-високо от Sonnet съдията?
    m = first.merge(second[["model", "task_id", "repeat", "judge_raw"]], on=["model", "task_id", "repeat"], suffixes=("_opus", "_sonnet"))
    display(m.groupby("model")[["judge_raw_opus", "judge_raw_sonnet"]].mean().round(2))
""")
code("""
# Случаите, в които съдията и ключовите думи са най-несъгласни -> прочети ги и реши кой е прав
qa = df[(df.category == "qa") & df["judge_score"].notna()].copy() if "judge_score" in df else df.iloc[:0]
if len(qa):
    qa["gap"] = (qa["judge_score"] - qa["score"]).abs()
    display(qa.sort_values("gap", ascending=False)[["model", "task_id", "score", "judge_score", "judge_reason", "text"]].head(8))
""")

md("""
## 11. Анализ на грешките

Средната оценка казва **колко**, грешките казват **защо**. Това е частта, която най-много впечатлява на интервю: не „модел X има 0.87“, а „модел X бърка сарказма и измисля отговори, когато откъсът няма информация“.
""")
code("""
fails = df[df.quality < 1].copy()
fails["text_short"] = fails["text"].str.slice(0, 160)
print("Брой непълни отговори по модел и категория:")
display(fails.pivot_table(index="model", columns="category", values="task_id", aggfunc="count", fill_value=0))
display(fails[["model", "task_id", "repeat", "quality", "text_short"]].sort_values(["task_id", "model"]).head(30))
""")
code("""
# Въпросите БЕЗ отговор в откъса: кой модел „халюцинира“ вместо да каже НЯМА ИНФОРМАЦИЯ?
na = df[df.task_id.isin(["qa_09", "qa_10"])]
na.groupby("model")["abstained"].mean().rename("дял правилни откази").to_frame()
""")
code("""
# Извличане: кои полета се бъркат най-често?
ex = df[df.category == "extraction"].explode("wrong_fields")
ex.dropna(subset=["wrong_fields"]).pivot_table(index="model", columns="wrong_fields", values="task_id", aggfunc="count", fill_value=0)
""")

md("""
## 12. Изводи (попълни след run-а)

Шаблон за README / интервю (замени с реалните числа):

> За 36 задачи на български **[модел A]** постигна **0.xx** (95% CI 0.xx–0.xx) при **$x.xx** за 1000 задачи и p50 **x.x s**. **[модел B]** беше статистически неразличим (p_a_better = 0.xx) при **N× по-ниска цена**. Повече effort на Opus **[помогна/не помогна]** основно при **[категория]**. Отвореният Qwen-3B беше **[добър за X / слаб за Y]**, а JSON-ът му беше валиден в **xx%** от случаите без structured outputs.
> **Препоръка:** [евтин модел] за тоналност и извличане, [силен модел] за QA/разсъждения → **routing** по тип задача намалява цената ~N× при загуба под X точки.

**Ограничения (кажи ги сам, преди да те питат):** малък набор (36), задачите са писани от мен (възможен bias), един съдия от същото семейство, латентността зависи от мрежата и натоварването, цените се менят.
""")

md("""
## 13. Въпроси от интервю

1. *Защо не просто MMLU?* → contamination, друг език/домейн, не мери твоя формат и твоите ограничения.
2. *Как оценяваш свободен текст?* → референтен отговор + рубрика + LLM-съдия; калибриране с човешки оценки; проверка на съгласие.
3. *Пристрастия на LLM-съдия?* → self-preference, verbosity, position, шум; смекчаване: друг съдия, pointwise, рубрика, анонимност.
4. *Как сравняваш два модела честно?* → едни и същи задачи, повторения, сдвоен bootstrap, макро средно по категории.
5. *Как смяташ цена?* → токени × цена; изходът (вкл. thinking) е по-скъп; цена на **решена** задача, не на заявка.
6. *Какво е Парето фронт?* → недоминираните компромиси качество/цена.
7. *Кога open-source модел?* → данни, които не бива да излизат навън, много голям обем, офлайн; цена = хардуер + поддръжка + по-ниско качество.
8. *Как намаляваш цената, без да губиш качество?* → по-нисък effort, по-малък модел за лесните задачи (routing), prompt caching за общ префикс, Batch API (−50%) за офлайн задачи.

## 14. Следващи стъпки
* Още задачи (поне 100–200) и **held-out** част, която не гледаш при писането на prompt-ове
* Human labels за 30–50 QA отговора → калибриране на съдията (Cohen's kappa)
* **Batch API** за евтино пускане; **prompt caching** при общ системен prompt
* Router: евтин модел първо, силен само при ниска увереност
* CI: eval-ът да се пуска при всяка промяна на prompt-а (regression тест за качество)
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "llm_eval.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(cells)} клетки -> {out}")
