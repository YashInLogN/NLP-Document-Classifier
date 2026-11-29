from ..models.bbc_classifier import BBCTextClassifier
import torch.nn as nn
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report
from pathlib import Path
from .train import main as prepare_data 
(
    vocab,
    label_to_id,
    id_to_label,
    y_train_tensor, 
    y_val_tensor,
    X_train_padded,
    X_val_padded,
    PAD_ID,
    UNK_ID,
    MAX_LENGTH,
    X_test_padded,
    y_test_tensor,
) = prepare_data()

def main():

    torch.manual_seed(42)

    vocab_size = len(vocab)
    num_classes = len(label_to_id)
    embedding_dim = 64

    model = BBCTextClassifier(
        vocab_size = vocab_size,
        num_classes = num_classes,
        embedding_dim = embedding_dim,
        PAD_ID = PAD_ID
    )

    sample_logits = model(X_train_padded[:5])
    sample_lables = y_train_tensor[:5]

    sample_predictions = torch.argmax(sample_logits, dim=1)

    print("Sample Predictions:", sample_predictions)
    print("Sample Labels:", sample_lables)
    print("Sample correct predictions: ", (sample_predictions == sample_lables).sum().item())

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    dataset = TensorDataset(X_train_padded, y_train_tensor)

    BATCH_SIZE=32

    data_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    epochs = 10

    for epoch in range(epochs):

        model.train()

        total_loss = 0
        total_correct = 0
        total_example = 0

        for batch_inputs, batch_labels in data_loader:
            optimizer.zero_grad()

            logits = model(batch_inputs)

            loss = criterion(logits, batch_labels)

            loss.backward()
            optimizer.step()

            batch_size = batch_labels.size(0)

            total_loss += loss.item() * batch_size
            total_correct += (torch.argmax(logits, dim=1) == batch_labels).sum().item()
            total_example += batch_size

        avg_epoch_loss = total_loss/ total_example
        avg_epoch_accuracy = total_correct / total_example

        model.eval()

        val_total_error = 0
        val_total_correct = 0
        val_total_example = 0

        with torch.no_grad():
            for start in range(0, len(X_val_padded), BATCH_SIZE):
                end = start + BATCH_SIZE
                batch_input = X_val_padded[start: end]
                batch_label = y_val_tensor[start: end]

                logits = model(batch_input)

                loss = criterion(logits, batch_label)

                batch_size = batch_label.size(0)

                val_total_error += loss.item() * batch_size
                val_total_correct += (torch.argmax(logits, dim=1) == batch_label).sum().item()
                val_total_example += batch_size

            val_avg_loss = val_total_error / val_total_example
            val_avg_accuracy = val_total_correct/ val_total_example

        print(
            f"Epoch: {epoch+1}/{epochs}, "
            f"Train Loss: {avg_epoch_loss:.4f}, "
            f"Train Accuracy: {avg_epoch_accuracy:.4f}, "
            f"Val Loss: {val_avg_loss:.4f}, "
            f"Val Accuracy: {val_avg_accuracy:.4f}"
        )



    model.eval()

    with torch.no_grad():
        logits = model(X_train_padded)
        predictions = torch.argmax(logits, dim=1)
    print("\n")
    print("Training Accuracy: ", (predictions == y_train_tensor).sum().item()/len(y_train_tensor))
    print(f"Corrected prediction: {(predictions == y_train_tensor).sum().item()} out of {len(y_train_tensor)}")

    model.eval()

    with torch.no_grad():
        logits = model(X_val_padded)
        predictions = torch.argmax(logits, dim=1)
    print("\n")
    print("Validation Accuracy: ", (predictions == y_val_tensor).sum().item()/len(y_val_tensor))
    print(f"Corrected predictinos: {(predictions == y_val_tensor).sum().item()} out of {len(y_val_tensor)}")

# finalising the model

    model.eval()

    with torch.no_grad():
        logits = model(X_test_padded)
        predictions = torch.argmax(logits, dim=1)

    print("\n")
    print("Testing Accuracy: ", (predictions == y_test_tensor).sum().item()/len(y_test_tensor))
    print(f"Corrected predictinos: {(predictions == y_test_tensor).sum().item()} out of {len(y_test_tensor)}")

    print(classification_report(
        y_test_tensor.cpu().numpy(),
        predictions.cpu().numpy(),
        labels= list(range(len(label_to_id))),
        target_names=[id_to_label[i] for i in range(len(id_to_label))]
    ))

# Saving the model

    model.eval()

    root_dir = Path(__file__).resolve().parents[2]

    model_dir = root_dir / "models"

    model_path = model_dir / "trained_bbc_text_classifier.pt"

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "config": {
            "vocab_size": len(vocab),
            "num_classes": num_classes,
            "embedding_dim": embedding_dim,
            "pad_id": PAD_ID,
            "unk_id": UNK_ID,
            "max_length": MAX_LENGTH
        },
    }

    torch.save(
        checkpoint,
        model_path
    )

    print(f"Model saved checkpoint to: {model_path}")


if __name__ == "__main__":
    main()
        


