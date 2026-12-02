from ..models.bilstm import BiLSTM
import torch
from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "BiLSTMTextClassifier.pt"


def load_model_and_checkpoint(checkpoint_path= CHECKPOINT_PATH):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model = BiLSTM(
        vocab_size = checkpoint["config"]["vocab_size"],
        num_classes = checkpoint["config"]["num_classes"],
        pad_id = checkpoint["config"]["pad_id"],
        embedding_dim=checkpoint["config"]["embedding_dim"],
        hidden_dim=checkpoint["config"]["hidden_dim"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint

def predict_category(text, model, checkpoint):

    if not isinstance(text, str):
        raise ValueError("Text must be a string.")

    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = " ".join(text.split())

    if not text:
        raise ValueError("Enter text containing some words.")

    max_length = checkpoint["config"]["max_length"]
    vocab = checkpoint["vocab"]
    unk_id = checkpoint["config"]["unk_id"]
    id_to_label = checkpoint["id_to_label"]

    tokens = text.split()

    token_ids = [
        vocab.get(token, unk_id)
        for token in tokens
    ][:max_length]

    input_tensor = torch.tensor([token_ids], dtype=torch.long)

    model.eval()

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.argmax(logits, dim=1)
        predicted_id = torch.argmax(probabilities, dim=1)

    predicted_label = checkpoint["id_to_label"][predicted_id]
    confidence = probabilities[0, predicted_id].item()

    return {
        "predicted_label": predicted_label,
        "confidence": confidence,
        "scores": {
            id_to_label[class_ids]: probabilities[0, class_ids].item()
            for class_ids in range(len(id_to_label))
        }
    }

