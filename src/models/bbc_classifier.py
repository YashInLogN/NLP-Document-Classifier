import torch.nn as nn

class BBCTextClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim, PAD_ID):
        super().__init__()
        
        self.embedding = nn.Embedding(
            num_embeddings= vocab_size,
            embedding_dim = embedding_dim,
            padding_idx = PAD_ID
        )

        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.pad_id = PAD_ID

    def forward(self, input_ids):

        embedding = self.embedding(input_ids)
        mask = input_ids.ne(self.pad_id).unsqueeze(-1)

        mask = mask.to(embedding.dtype)

        document_vector = ((embedding * mask).sum(dim=1))/mask.sum(dim=1).clamp_min(1)

        logits = self.classifier(document_vector)

        return logits