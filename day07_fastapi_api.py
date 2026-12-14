"""
День 7 — REST API на FastAPI (альтернатива Gradio).

Запуск из папки проекта:
    pip install fastapi uvicorn transformers torch
    uvicorn api:app --reload

Документация Swagger после запуска:
    http://127.0.0.1:8000/docs

Ожидается, что папка ./fine_tuned_model была создана в Дне 5.
Перед запуском проверьте LABEL_MAP.
"""

from pathlib import Path
from typing import Dict

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = Path("./fine_tuned_model")
MAX_LENGTH = 128

# Заполните по кодировке классов вашего датасета.
# Например: {0: "Negative", 1: "Positive"}
# Для трёх классов: {0: "Negative", 1: "Neutral", 2: "Positive"}
LABEL_MAP = {}


def get_device() -> torch.device:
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

app = FastAPI(
    title="Sentiment Analysis API",
    description="API для классификации тональности текста с fine-tuned Transformer.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Текст для анализа")


def get_label_name(class_id: int) -> str:
    if class_id in LABEL_MAP:
        return LABEL_MAP[class_id]

    model_labels = getattr(model.config, "id2label", {}) or {}
    configured_name = model_labels.get(class_id, model_labels.get(str(class_id)))

    if configured_name and not str(configured_name).startswith("LABEL_"):
        return str(configured_name)

    return str(class_id)


@app.get("/")
def root() -> Dict[str, str]:
    return {"message": "Sentiment Analysis API is running"}


@app.post("/predict")
def predict(request: PredictionRequest) -> Dict[str, object]:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Текст не должен быть пустым.")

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

    probability_map = {
        get_label_name(class_id): float(probability)
        for class_id, probability in enumerate(
            probabilities.detach().cpu().tolist()
        )
    }

    return {
        "text": text,
        "prediction_id": predicted_id,
        "prediction": get_label_name(predicted_id),
        "probabilities": probability_map,
    }
