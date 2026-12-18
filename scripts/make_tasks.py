"""Генерира data/tasks.jsonl (наборът от задачи). Пусни веднъж:  python scripts/make_tasks.py

QA задачите взимат контекста от записките в rag_chatbot/sample_docs (ако папката е
до тази), иначе от data/course_sections.json, което скриптът записва при първото пускане.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT.parent / "rag_chatbot" / "sample_docs"
SECTIONS_CACHE = ROOT / "data" / "course_sections.json"


def load_sections():
    if DOCS.exists():
        out = {}
        for f in sorted(DOCS.glob("*.md")):
            parts = re.split(r"^## ", f.read_text(encoding="utf-8"), flags=re.M)[1:]
            for p in parts:
                title, _, body = p.partition("\n")
                out[f"{f.stem}#{title.strip()}"] = body.strip()
        SECTIONS_CACHE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return out
    return json.loads(SECTIONS_CACHE.read_text(encoding="utf-8"))


S = load_sections()
tasks = []

# --- 1. Тоналност (етикет: positive / negative / mixed) -----------------------
SENT = [
    ("Батерията издържа два дни, екранът е чудесен. Най-добрата покупка тази година!", "positive"),
    ("Пратката дойде след три седмици, кутията беше смачкана, а поддръжката не вдига телефона.", "negative"),
    ("Храната беше вкусна, но чакахме цял час и сервитьорът беше груб.", "mixed"),
    ("Е, браво. Платих 300 евро, за да ми спре да работи след седмица. Страхотно качество, няма що.", "negative"),  # сарказъм
    ("Не мога да кажа, че съм разочарован – филмът надмина очакванията ми.", "positive"),  # двойно отрицание
    ("Хотелът е на две крачки от плажа, стаите са чисти, персоналът – усмихнат.", "positive"),
    ("Курсът започна интересно, но след третата седмица стана скучен и неорганизиран.", "negative"),
    ("Цената е висока, обаче качеството си заслужава всеки цент.", "positive"),
    ("Приложението е удобно, но изяжда батерията и често забива.", "mixed"),
    ("Никога повече няма да поръчам оттук.", "negative"),
]
for i, (txt, lab) in enumerate(SENT, 1):
    tasks.append({
        "id": f"sent_{i:02d}", "category": "sentiment",
        "prompt": "Определи тоналността на ревюто. Отговори САМО с една дума: positive, negative или mixed.\n\nРевю: " + txt,
        "expected": lab, "scorer": "label", "labels": ["positive", "negative", "mixed"],
    })

# --- 2. Извличане на структурирани данни (JSON) --------------------------------
EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "person": {"type": ["string", "null"]},
        "organization": {"type": ["string", "null"]},
        "city": {"type": ["string", "null"]},
        "date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        "amount": {"type": ["number", "null"]},
        "currency": {"type": ["string", "null"], "description": "ISO код: EUR, BGN, USD"},
    },
    "required": ["person", "organization", "city", "date", "amount", "currency"],
    "additionalProperties": False,
}
EXTR = [
    ("Здравейте, казвам се Мария Петрова от „Зелена градина“ ООД. Потвърждавам поръчката за 1 250,50 евро с доставка в Пловдив на 3 март 2027 г.",
     {"person": "Мария Петрова", "organization": "Зелена градина ООД", "city": "Пловдив", "date": "2027-03-03", "amount": 1250.5, "currency": "EUR"}),
    ("Фактура № 448 към ТехноСофт АД, гр. София. Сума за плащане: 980 лв. Падеж: 15.01.2026. Отговорно лице: инж. Георги Иванов.",
     {"person": "Георги Иванов", "organization": "ТехноСофт АД", "city": "София", "date": "2026-01-15", "amount": 980, "currency": "BGN"}),
    ("Конференцията на Varna AI Meetup ще се проведе във Варна на 12.06.2027. Входът е безплатен. Организатор: Иван Колев.",
     {"person": "Иван Колев", "organization": "Varna AI Meetup", "city": "Варна", "date": "2027-06-12", "amount": 0, "currency": None}),
    ("Обява: Търсим ML инженер в Бургас. Заплата до 4500 евро. Кандидатствайте до 30 април 2027.",
     {"person": None, "organization": None, "city": "Бургас", "date": "2027-04-30", "amount": 4500, "currency": "EUR"}),
    ("На 1 декември 2026 г. Петя Димитрова дари $200 на фондация „Читалище 21“ в Русе.",
     {"person": "Петя Димитрова", "organization": "Читалище 21", "city": "Русе", "date": "2026-12-01", "amount": 200, "currency": "USD"}),
    ("Срещата с клиента е отложена. Ще ви пиша, когато имам нова дата. Поздрави, Стефан",
     {"person": "Стефан", "organization": None, "city": None, "date": None, "amount": None, "currency": None}),
    ("Banka DSK, клон Стара Загора: превод от Николай Тодоров на стойност 75,99 EUR, извършен на 2027-02-28.",
     {"person": "Николай Тодоров", "organization": "Банка ДСК", "city": "Стара Загора", "date": "2027-02-28", "amount": 75.99, "currency": "EUR"}),
    ("Билетите за концерта в Зала 1 на НДК, София, струват по 60 лева и са в продажба от 5 януари 2026 г.",
     {"person": None, "organization": "НДК", "city": "София", "date": "2026-01-05", "amount": 60, "currency": "BGN"}),
]
for i, (txt, exp) in enumerate(EXTR, 1):
    tasks.append({
        "id": f"extract_{i:02d}", "category": "extraction",
        "prompt": ("Извлечи от текста полетата person, organization, city, date (YYYY-MM-DD), amount (число) и currency "
                   "(ISO код: EUR, BGN, USD). Ако полето липсва, сложи null. Върни САМО JSON обект.\n\nТекст: " + txt),
        "expected": exp, "scorer": "json_fields", "json_schema": EXTRACT_SCHEMA,
    })

# --- 3. Въпроси върху записките от курса (grounded QA) --------------------------
QA = [
    ("01_neural_networks_basics#Активационни функции", "Защо ReLU е стандартният избор за скритите слоеве?",
     "Защото е евтина за изчисление и не се насища за положителни стойности (за разлика от sigmoid/tanh), което намалява проблема с изчезващия градиент.",
     [["евтин", "бърз"], ["насища", "насищане"]]),
    ("01_neural_networks_basics#Изчезващ и експлодиращ градиент", "Кои техники помагат срещу изчезващия градиент? Изброй поне три.",
     "ReLU активации, добра инициализация (He, Glorot), batch normalization, остатъчни връзки и gradient clipping.",
     [["relu"], ["инициализация", "he", "glorot", "xavier"], ["batch norm", "batchnorm", "batch normalization"], ["остатъчни", "residual"]]),
    ("02_keras_api#Callbacks", "Какво прави EarlyStopping с restore_best_weights=True?",
     "Спира обучението, когато наблюдаваната метрика (напр. val_loss) спре да се подобрява за patience епохи, и връща теглата от най-добрата епоха.",
     [["спира", "прекратява"], ["най-добр"]]),
    ("02_keras_api#Functional API", "Кога е нужен Functional API вместо Sequential?",
     "Когато моделът има няколко входа или изхода, разклонения, споделени слоеве или остатъчни връзки, т.е. не е линеен стек.",
     [["няколко вход", "няколко изход", "множество вход", "множество изход", "повече от един"], ["разклонен", "споделен", "остатъчн"]]),
    ("03_cnn_transfer_learning#Transfer learning", "Какви са двата етапа при transfer learning и защо learning rate-ът при fine-tuning е малък?",
     "Първо се замразява базата и се обучава само новата глава (feature extraction); после се размразяват горните слоеве и се дообучават с малък learning rate, за да не се разрушат вече научените признаци.",
     [["замраз", "freeze"], ["малък learning rate", "малка скорост", "нисък learning rate", "малък lr", "1e-5"]]),
    ("04_rnn_lstm#LSTM", "Кои са трите порти в LSTM клетката?",
     "Forget gate (порта за забравяне), input gate (входна порта) и output gate (изходна порта).",
     [["forget", "забрав"], ["input", "входн"], ["output", "изходн"]]),
    ("05_transformers_attention#Self-attention", "Защо в attention формулата се дели на √d_k?",
     "За да не стават скаларните произведения твърде големи и softmax да не се насища.",
     [["softmax"], ["насит", "насищ", "големи"]]),
    ("05_transformers_attention#Сложност", "Каква е сложността на self-attention спрямо дължината на последователността и защо?",
     "Квадратична, O(n²), защото всеки токен се сравнява с всеки друг.",
     [["o(n²)", "o(n^2)", "квадратич"], ["всеки"]]),
    # без отговор в контекста -> моделът трябва да каже, че няма информация
    ("04_rnn_lstm#GRU", "Колко параметъра има GPT-4?", "NO_ANSWER", []),
    ("02_keras_api#Записване на модели", "Коя е най-добрата стойност за learning rate на Adam при BERT?", "NO_ANSWER", []),
]
QA_INSTR = ("Отговори на въпроса САМО въз основа на откъса от записките. Отговори кратко (1–3 изречения) на български. "
            "Ако откъсът не съдържа отговора, напиши точно: НЯМА ИНФОРМАЦИЯ.")
for i, (sec, q, ref, kw) in enumerate(QA, 1):
    tasks.append({
        "id": f"qa_{i:02d}", "category": "qa",
        "prompt": f"{QA_INSTR}\n\n<откъс>\n{S[sec]}\n</откъс>\n\nВъпрос: {q}",
        "question": q, "expected": ref, "keywords": kw, "source": sec,
        "scorer": "qa",
    })

# --- 4. Текстови задачи с числов отговор (reasoning) ----------------------------
MATH = [
    ("Модел обработва 1 200 заявки на час. Колко заявки обработва за 2 дни и половина?", 72000),
    ("Входните токени струват 4 долара за милион, а изходните 20 долара за милион. Колко долара струва заявка с 50 000 входни и 10 000 изходни токена?", 0.4),
    ("Датасет има 8 000 примера. 20% отиват за тест, а от останалите 10% за валидация. Колко примера остават за обучение?", 5760),
    ("Конволюционен слой има 32 филтъра с размер 3×3 върху вход с 3 канала. Колко параметъра има слоят, включително bias-овете?", 896),
    ("Иван е по-висок от Мария. Мария е по-висока от Петър. Петър е по-висок от Ана. Колко от тях са по-ниски от Иван?", 3),
    ("Цената на GPU е 0,35 евро на час. Обучение трае 3 часа и 40 минути. Колко евро струва? Закръгли до стотинки.", 1.28),
    ("Влак тръгва от София в 08:15 и пристига във Варна в 15:45. Колко минути е пътувал?", 450),
    ("В клас има 28 ученици. Половината играят футбол, 10 играят баскетбол, а 4 играят и двете. Колко ученици не играят нито едно от двете?", 8),
]
for i, (q, ans) in enumerate(MATH, 1):
    tasks.append({
        "id": f"math_{i:02d}", "category": "reasoning",
        "prompt": q + "\n\nРеши задачата. На последния ред напиши само крайния отговор като число във формат: ОТГОВОР: <число>",
        "expected": ans, "scorer": "numeric",
    })

out = ROOT / "data" / "tasks.jsonl"
with out.open("w", encoding="utf-8") as f:
    for t in tasks:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
print(f"{len(tasks)} задачи -> {out}")
