# Sentiment Analysis с Transformers

## Описание

Проект по классификации тональности текстов с использованием предобученной трансформерной модели и fine-tuning.

В рамках проекта:
- построен baseline на CLS-эмбеддингах и Logistic Regression (День 4);
- выполнен fine-tuning Transformer для классификации (День 5);
- проведено сравнение моделей на тестовой выборке (День 6);
- выполнен анализ ошибок и подготовлено демо-приложение (День 7).

> Заполните все поля в квадратных скобках и замените демонстрационные значения метрик реальными результатами своего эксперимента.

## Структура проекта

```text
project/
├── fine_tuned_model/              # сохранённая модель и токенизатор (День 5)
├── transformers_day04.ipynb       # baseline: извлечение эмбеддингов и Logistic Regression
├── transformers_day05.ipynb       # fine-tuning модели
├── transformers_day06.ipynb       # инференс и сравнение моделей
├── transformers_day07.ipynb       # анализ ошибок
├── day07_gradio_app.py            # демо-интерфейс Gradio
├── day07_fastapi_api.py           # REST API FastAPI (альтернатива Gradio)
├── error_analysis.txt             # сохранённый анализ ошибок
├── comparison_results.txt         # метрики сравнения моделей
└── README.md                      # документация проекта
```

## Данные и метки классов

- Датасет: [название / источник датасета]
- Текстовая колонка: `text`
- Колонка меток: `label`
- Классы: [перечислите классы]
- Соответствие ID классам:
  - `0` — [название класса]
  - `1` — [название класса]
  - `2` — [название класса, если используется]

Укажите только те классы, которые действительно присутствуют в датасете. Числовые ID в приложении должны совпадать с кодировкой, использованной при обучении модели.

## Используемые технологии

- Python
- PyTorch
- Hugging Face Transformers
- pandas и NumPy
- scikit-learn
- Gradio и/или FastAPI

## Установка зависимостей

Рекомендуется запускать команды из корневой папки проекта в активированном виртуальном окружении.

### Основные зависимости

```bash
pip install torch transformers pandas numpy scikit-learn joblib matplotlib seaborn
```

### Для Gradio

```bash
pip install gradio
```

### Для FastAPI

```bash
pip install fastapi uvicorn
```

## Запуск демо

Перед запуском убедитесь, что каталог `fine_tuned_model/` существует и содержит файлы модели и токенизатора, сохранённые в Дне 5.

### Вариант 1 — Gradio

В файле `day07_gradio_app.py` при необходимости заполните `LABEL_MAP` в соответствии с метками датасета.

```bash
python day07_gradio_app.py
```

Откройте локальный URL, напечатанный Gradio. Обычно это:

`http://127.0.0.1:7860`

### Вариант 2 — FastAPI (альтернатива)

В файле `day07_fastapi_api.py` проверьте `LABEL_MAP`.

```bash
uvicorn day07_fastapi_api:app --reload
```

Swagger UI:

`http://127.0.0.1:8000/docs`

Пример тела POST-запроса `/predict`:

```json
{
  "text": "This movie was absolutely fantastic!"
}
```

FastAPI не является обязательным дополнением к Gradio в исходном задании: это альтернативный способ предоставить демонстрационный интерфейс.

## Результаты экспериментов

### Baseline — День 4

- Модель-экстрактор признаков: [например, distilbert-base-uncased]
- Классификатор: Logistic Regression
- Macro F1: [значение]
- Accuracy: [значение]

### Fine-tuned модель — День 5 / День 6

- Базовая модель: [название модели]
- Количество эпох: [число]
- Macro F1: [значение]
- Accuracy: [значение]

### Сравнение

- Разница macro F1: [значение]
- Относительное изменение macro F1: [значение или N/A]
- Лучшая модель по macro F1: [название]

Метрики должны быть получены на одной и той же тестовой выборке с одинаковым кодированием меток классов.

## Анализ ошибок

Файл `error_analysis.txt` содержит:
- общее количество ошибок;
- False Positive и False Negative (для выбранного определения положительного класса);
- примеры неверных предсказаний;
- сравнение длины ошибочных и всех текстов;
- наблюдения о типичных причинах ошибок.

Основные наблюдения:

1. [Наблюдение 1]
2. [Наблюдение 2]
3. [Наблюдение 3]

## Использование модели в Python

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_dir = "./fine_tuned_model"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir)
model.eval()

text = "Your text here"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)

with torch.no_grad():
    outputs = model(**inputs)

probabilities = torch.softmax(outputs.logits, dim=1)
prediction_id = int(torch.argmax(probabilities, dim=1).item())

print("Predicted class ID:", prediction_id)
print("Probabilities:", probabilities[0].tolist())
```

Для запуска на GPU переместите модель и входные тензоры на одно и то же устройство.

## Ограничения

- Качество модели зависит от состава, объёма и разметки датасета.
- Ошибки могут возникать на сарказме, отрицаниях, смешанной тональности и неоднозначных фразах.
- Вероятности модели не гарантируют корректность предсказания.
- Названия классов в интерфейсе должны совпадать с реальной кодировкой меток.

## Автор

[Ваше имя / никнейм]

## Лицензия и источник данных

[Укажите лицензию модели и условия использования датасета, если применимо.]
