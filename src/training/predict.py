import re
import torch
import torch.nn as nn
from pathlib import Path
from ..models.bbc_classifier import BBCTextClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "trained_bbc_text_classifier.pt"

def load_model_and_checkpoint(Checkpoint= CHECKPOINT_PATH):
    checkpoint = torch.load(
        Checkpoint,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    model = BBCTextClassifier(
        vocab_size=config["vocab_size"],
        num_classes=config["num_classes"],
        embedding_dim=config["embedding_dim"],
        PAD_ID=config["pad_id"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


def predict_category(text, model, checkpoint):
    if not isinstance(text, str):
        raise ValueError("Text must be a string")

    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)

    text = " ".join(text.split())

    if not text:
        raise ValueError("Enter text containing some words.")

    tokens = text.split()

    max_length = checkpoint["config"]["max_length"]
    vocab = checkpoint["vocab"]
    unk_id = checkpoint["config"]["unk_id"]

    token_ids = [
        vocab.get(token, unk_id)
        for token in tokens
    ][:max_length]

    input_tensor = torch.tensor([token_ids], dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)
        predicted_id = probabilities.argmax(dim=1).item()

    predicted_label = checkpoint["id_to_label"][predicted_id]
    confidence = probabilities[0, predicted_id].item()
    id_to_label = checkpoint["id_to_label"]

    return {
        "predicted_label": predicted_label,
        "confidence": confidence,
        "scores": {
            id_to_label[class_id]: probabilities[0, class_id].item()
            for class_id in range(len(id_to_label))
        },
    }



