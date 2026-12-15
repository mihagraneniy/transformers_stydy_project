# Детекция расистских и сексистских твитов с Transformers

## Описание

Учебный недельный проект по изучению трансформеров. Задача — бинарная классификация твитов:
обычный твит или расистский/сексистский.

В рамках проекта:
- дни 1–3: токенизация, эмбеддинги и визуализация attention (`transformers_homework.ipynb`);
- день 4: baseline — CLS-эмбеддинги замороженного DistilBERT + Logistic Regression;
- день 5: fine-tuning DistilBERT для классификации;
- день 6: инференс и сравнение моделей на одной тестовой выборке;
- день 7: анализ ошибок, демо-приложение (Gradio) и REST API (FastAPI).

## Структура проекта

```text
transformers_stydy_project/
├── dataset/
│   ├── train_tweet.csv            # размеченные твиты (id, label, tweet)
│   └── test_tweets.csv            # твиты без меток (для оценки не используется)
├── transformers_homework.ipynb    # дни 1–3
├── attention_*.png                # визуализации attention (дни 1–3)
├── day4/
│   ├── transformers_day04.ipynb   # baseline: CLS-эмбеддинги + Logistic Regression
│   ├── baseline_results.txt
│   └── baseline_model.pkl
├── day5/
│   ├── transformers_day05.ipynb   # fine-tuning DistilBERT
│   ├── fine_tuned_results.txt
│   └── fine_tuning_history.png
├── day6/
│   ├── transformers_day06.ipynb   # сравнение моделей
│   ├── comparison_results.txt
│   ├── confusion_matrix_baseline.png
│   ├── confusion_matrix_finetuned.png
│   └── test_predictions.csv       # предсказания обеих моделей на тесте
├── day7/
│   ├── transformers_day07.ipynb   # анализ ошибок
│   ├── error_analysis.txt
│   ├── app.py                     # демо-интерфейс Gradio
│   └── api.py                     # REST API FastAPI (альтернатива Gradio)
└── README.md
```

Папка `fine_tuned_model/` (веса модели, ~270 МБ) в репозиторий не входит из-за лимита GitHub:
её создаёт ноутбук Дня 5 (`model.save_pretrained('./fine_tuned_model')`).

## Данные и классы

- Датасет: твиты с разметкой расизма/сексизма (`dataset/train_tweet.csv`, 31 962 твита).
- Текстовая колонка: `tweet`, колонка меток: `label`.
- Классы:
  - `0` — Normal (обычный твит), 29 720 примеров (93%);
  - `1` — Racist/Sexist (расистский или сексистский твит), 2 242 примера (7%).
- Разбиение: train 25 569 / test 6 393, `test_size=0.2`, `stratify=label`, `random_state=42` —
  одинаковое в днях 4–6, поэтому модели сравниваются на одних и тех же твитах.

Из-за дисбаланса классов основная метрика — macro F1, а не accuracy
(модель, всегда отвечающая «0», получила бы accuracy ≈ 0.93).

## Используемые технологии

- Python, PyTorch
- Hugging Face Transformers (`distilbert-base-uncased`)
- pandas, NumPy, scikit-learn
- matplotlib, seaborn
- Gradio, FastAPI + uvicorn
- Google Colab (GPU T4) для обучения

## Установка зависимостей

```bash
pip install torch transformers pandas numpy scikit-learn joblib matplotlib seaborn
pip install gradio            # для демо
pip install fastapi uvicorn   # для API
```

## Запуск демо

Скрипты ищут модель в `./fine_tuned_model` (или распаковывают `./fine_tuned_model.zip`)
рядом с собой, поэтому запускайте их из папки, где лежит модель.

### Вариант 1 — Gradio

```bash
cd day7
python app.py
```

Откройте http://127.0.0.1:7860. В Google Colab приложение само запускается с `share=True`
и печатает публичную ссылку.

### Вариант 2 — FastAPI

```bash
cd day7
uvicorn api:app --reload
```

Swagger UI: http://127.0.0.1:8000/docs

Пример запроса `POST /predict`:

```json
{
  "text": "@user happy birthday!!! have a great day #bihday"
}
```

Ответ содержит `prediction_id`, `prediction` (Normal / Racist/Sexist) и вероятности классов.

## Результаты

Все метрики получены на одной тестовой выборке (6 393 твита, из них 448 класса 1).

| Модель | Macro F1 | Accuracy | F1 класса 1 | Recall класса 1 |
|---|---|---|---|---|
| Baseline: CLS-эмбеддинги + Logistic Regression (день 4) | 0.7976 | 0.9548 | 0.6192 | 0.5246 |
| Fine-tuned DistilBERT, 3 эпохи (день 5) | **0.8718** | **0.9673** | **0.7611** | **0.7433** |

- Разница macro F1: +0.0742, относительное улучшение: **+9.30%**.
- Лучшая модель: fine-tuned DistilBERT.
- Основной выигрыш — на редком классе 1: пропущенных оскорбительных твитов стало
  115 вместо 213, ложных срабатываний — 94 вместо 76.
- Лучшая эпоха fine-tuning — 2-я (val macro F1 0.8871); сохранена модель после 3-й.

## Анализ ошибок

Файл `day7/error_analysis.txt` содержит число ошибок fine-tuned модели
(209: 94 False Positive и 115 False Negative, положительный класс — `1`),
примеры неверных предсказаний, сравнение длины ошибочных и всех текстов и наблюдения
о причинах ошибок.

Основные наблюдения:

1. Модель чаще пропускает оскорбительные твиты (25.7% класса 1), чем ошибается на обычных (1.6%).
2. Ложные срабатывания — на твитах с «острой» лексикой и хэштегами про расу, пол и политику,
   в том числе на твитах, которые осуждают расизм.
3. Пропуски — на оскорблениях без явных слов: ключевое слово вырезано из текста
   или сексизм выражен косвенно; в таких твитах мало хэштегов.
4. Часть ошибок похожа на шум разметки; длина текста на ошибки почти не влияет.
5. Fine-tuning исправил 162 ошибки baseline и добавил 82 новые.

## Использование модели в Python

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained("./fine_tuned_model")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model.eval()

labels = {0: "Normal", 1: "Racist/Sexist"}

inputs = tokenizer("Your tweet here", return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    outputs = model(**inputs)

probabilities = torch.softmax(outputs.logits, dim=1)[0]
prediction = int(torch.argmax(probabilities))
print(labels[prediction], probabilities.tolist())
```

Токенизатор берётся у исходной модели: при fine-tuning он не меняется.

## Ограничения

- Модель реагирует на отдельные слова и хэштеги (`hate`, `#racism`) и может пометить твит,
  который осуждает расизм, как расистский.
- Класс 1 редкий (7%), поэтому около четверти оскорбительных твитов модель всё ещё пропускает.
- Твиты содержат сленг, хэштеги и испорченную кодировку символов.
- Модель обучена на английских твитах и не подходит для других языков и типов текстов.
- Вероятность модели — не гарантия правильности ответа.

## Автор

mihagraneniy
