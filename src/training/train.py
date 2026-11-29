import torch
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import Counter
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

PAD_ID = 0
UNK_ID = 1
MAX_LENGTH = 512

def main():
    data_dir = Path(__file__).resolve().parents[2]
    data = data_dir / "data" / "raw" / "bbc-text.csv"

    X_train, X_val, y_train, y_val, X_test, y_test = preprocessed_data(data)

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    vocab = {
        PAD_TOKEN: PAD_ID,
        UNK_TOKEN: UNK_ID
    }

    label_to_id = {
        label :idx
        for idx, label in enumerate(sorted(y_train.unique()))
    }

    id_to_label = {
        idx: label
        for label, idx in label_to_id.items()
    }

    words_count = Counter(
        word
        for text in X_train
        for word in text.split()
    )

    for word in words_count:
        vocab[word] = len(vocab)

    X_train_ids = [
        tokenise_encode(text, vocab)[1]
        for text in X_train
    ]

    X_val_ids = [
        tokenise_encode(text, vocab)[1]
        for text in X_val
    ]

    X_test_ids = [
        tokenise_encode(text, vocab)[1]
        for text in X_test
    ]

    y_train_ids = [
        label_to_id[label]
        for label in y_train
    ]

    y_val_ids = [
        label_to_id[label]
        for label in y_val
    ]

    y_test_ids = [
        label_to_id[label]
        for label in y_test
    ]


    y_train_tensor = torch.tensor(y_train_ids, dtype=torch.long)
    y_val_tensor = torch.tensor(y_val_ids, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test_ids, dtype=torch.long)

    X_train_ids = truncate_sequences(X_train_ids)
    X_val_ids = truncate_sequences(X_val_ids)
    X_test_ids = truncate_sequences(X_test_ids)

    X_train_tensor = [
        torch.tensor(x, dtype=torch.long) for x in X_train_ids
    ]

    X_val_tensor = [
        torch.tensor(x, dtype=torch.long) for x in X_val_ids
    ]


    X_train_padded = pad_sequence(
        X_train_tensor,
        batch_first = True,
        padding_value = PAD_ID
    )

    X_val_padded = pad_sequence(
        X_val_tensor,
        batch_first=True,
        padding_value= PAD_ID
    )

    X_test_padded = pad_sequence(
        [torch.tensor(x, dtype=torch.long) for x in X_test_ids],
        batch_first=True,
        padding_value=PAD_ID
    )


    return (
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
        y_test_tensor
    )



def truncate_sequences(X):
    X = [
        x[:MAX_LENGTH] for x in X
    ]

    return X

def tokenise_encode(text, vocab):
    tokens = text.split()
    tokens_id = [vocab.get(token, UNK_ID) for token in tokens]
    return tokens, tokens_id

def preprocessed_data(data_path):
    df = pd.read_csv(data_path)
    df["articles"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.replace(r"[^\w\s]", " ", regex=True).str.strip()

    df = df.drop_duplicates(subset="articles").copy()

    X = df["articles"]
    y = df["category"]

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val)

    return X_train, X_val, y_train, y_val, X_test, y_test


if __name__ == "__main__":
    main()