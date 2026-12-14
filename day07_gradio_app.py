"""
День 7 — демонстрационное приложение Gradio.

Запуск из папки проекта:
    pip install gradio transformers torch
    python app.py

Ожидается, что папка ./fine_tuned_model была создана в Дне 5.
Перед запуском проверьте LABEL_MAP: индексы должны соответствовать
кодировке классов, использованной при обучении модели.
"""

from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = Path("./fine_tuned_model")
MAX_LENGTH = 128

# Заполните в соответствии с реальными классами вашего датасета.
# Пример для бинарной классификации:
# LABEL_MAP = {0: "Negative", 1: "Positive"}
# Пример для трёх классов:
# LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
LABEL_MAP = {}


def get_device() -> torch.device:
    """Выбирает GPU, если он доступен, иначе CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


if not MODEL_DIR.exists():
    raise FileNotFoundError(
        f"Не найдена папка модели: {MODEL_DIR.resolve()}. "
        "Сначала выполните fine-tuning в Дне 5 и сохраните модель."
    )

DEVICE = get_device()

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
model.to(DEVICE)
model.eval()


def get_label_name(class_id: int) -> str:
    """Возвращает понятное имя класса или его числовой ID."""
    if class_id in LABEL_MAP:
        return LABEL_MAP[class_id]

    # Конфигурация модели может содержать id2label.
    model_labels = getattr(model.config, "id2label", {}) or {}
    configured_name = model_labels.get(class_id, model_labels.get(str(class_id)))

    if configured_name and not str(configured_name).startswith("LABEL_"):
        return str(configured_name)

    return str(class_id)


def predict_sentiment(text: str) -> str:
    """Классифицирует один текст и возвращает метку с вероятностями."""
    if not isinstance(text, str) or not text.strip():
        return "Введите непустой текст."

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_id = int(torch.argmax(probabilities).item())

    lines = [
        f"Prediction: {get_label_name(predicted_id)}",
        "",
        "Probabilities:",
    ]

    for class_id, probability in enumerate(probabilities.detach().cpu().tolist()):
        lines.append(
            f"{get_label_name(class_id)}: {probability * 100:.2f}%"
        )

    return "\n".join(lines)


demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        lines=3,
        placeholder="Введите текст для анализа...",
        label="Текст",
    ),
    outputs=gr.Textbox(label="Результат"),
    title="Sentiment Analysis с Transformers",
    description="Введите текст, чтобы получить прогноз тональности.",
)


if __name__ == "__main__":
    demo.launch()
