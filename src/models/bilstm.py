import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, num_classes, pad_id, embedding_dim=64, hidden_dim=128, num_layers=1, dropout=0.3):
        super().__init__()

        self.pad_id = pad_id

        self.embed_dropout = nn.Dropout(dropout)

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_id
        )

        self.lstm = nn.LSTM(
            input_size= embedding_dim,
            hidden_size= hidden_dim,
            num_layers= num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, input_ids):
        emb = self.embed_dropout(self.embedding(input_ids))

        length = input_ids.ne(self.pad_id)
        mask = length.sum(dim=1).clamp_min(1).cpu()

        packed = pack_padded_sequence(
            emb, length, batch_first=True, enforce_sorted=False
        )

        packed_out, _ = self.lstm(packed)

        out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=input_ids.size(1)
        )

        mask = mask.unsqueeze(-1)
        max_pool = out.masked_fill(~mask, -1e9).max(dim=1).values
        mean_pool = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

        doc = torch.cat([max_pool, mean_pool], dim=1)
        return self.classifier(self.dropout(doc))





