"""
День 7 — демонстрационное приложение Gradio.

Модель определяет, является ли твит расистским/сексистским.

Запуск из папки, где лежат app.py и fine_tuned_model/ (или fine_tuned_model.zip):
    pip install gradio transformers torch
    python app.py

Локально интерфейс откроется на http://127.0.0.1:7860,
в Colab Gradio напечатает публичную ссылку (share=True).
"""

import os
import sys
import zipfile
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = Path("./fine_tuned_model")
MODEL_ZIP = Path("./fine_tuned_model.zip")
BASE_MODEL_NAME = "distilbert-base-uncased"   # токенизатор при fine-tuning не менялся
MAX_LENGTH = 128

# Кодировка классов датасета train_tweet.csv (как в Днях 4–6)
LABEL_MAP = {0: "Normal", 1: "Racist/Sexist"}


def get_device() -> torch.device:
    """Выбирает GPU, если он доступен, иначе CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


if not MODEL_DIR.exists() and MODEL_ZIP.exists():
    with zipfile.ZipFile(MODEL_ZIP) as zf:
        zf.extractall(".")

if not MODEL_DIR.exists():
    raise FileNotFoundError(
        f"Не найдена папка модели: {MODEL_DIR.resolve()}. "
        "Положите рядом fine_tuned_model/ или fine_tuned_model.zip из Дня 5."
    )

DEVICE = get_device()

# В fine_tuned_model может не быть файлов словаря: тогда берём исходный токенизатор.
if (MODEL_DIR / "tokenizer.json").exists() or (MODEL_DIR / "vocab.txt").exists():
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
else:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
model.to(DEVICE)
model.eval()


def get_label_name(class_id: int) -> str:
    """Возвращает понятное имя класса или его числовой ID."""
    if class_id in LABEL_MAP:
        return LABEL_MAP[class_id]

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
        lines.append(f"{get_label_name(class_id)}: {probability * 100:.2f}%")

    return "\n".join(lines)


demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        lines=3,
        placeholder="Введите твит на английском...",
        label="Текст",
    ),
    outputs=gr.Textbox(label="Результат"),
    title="Детектор расистских и сексистских твитов",
    description=(
        "Fine-tuned DistilBERT (distilbert-base-uncased), обученный на датасете "
        "твитов: класс Normal — обычный твит, Racist/Sexist — расистский или сексистский."
    ),
    examples=[
        ["@user happy birthday!!! have a great day #bihday"],
        ["@user so sad to see this hate in our country #racism"],
        ["This movie was absolutely fantastic!"],
    ],
)


if __name__ == "__main__":
    in_colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
    demo.launch(share=in_colab)
