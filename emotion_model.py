import torch
from transformers import pipeline

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

_emotion_classifier = None


def get_emotion_classifier():
    global _emotion_classifier

    if _emotion_classifier is None:
        device = 0 if torch.cuda.is_available() else -1

        _emotion_classifier = pipeline(
            "text-classification",
            model=MODEL_NAME,
            top_k=None,
            device=device,
        )

    return _emotion_classifier


def detect_emotion(text):
    if not text or not text.strip():
        return None

    classifier = get_emotion_classifier()

    results = classifier(text)[0]
    results = sorted(
        results,
        key=lambda x: x["score"],
        reverse=True,
    )

    primary = results[0]
    secondary = results[1]

    return {
        "primary_emotion": primary["label"],
        "primary_score": float(primary["score"]),
        "secondary_emotion": secondary["label"],
        "secondary_score": float(secondary["score"]),
        "all_scores": {
            item["label"]: float(item["score"])
            for item in results
        },
    }