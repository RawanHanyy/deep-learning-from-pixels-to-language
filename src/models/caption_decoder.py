"""LSTM caption decoder conditioned on pooled image features."""

import torch
from torch import nn


class CaptionDecoder(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        vocabulary_size: int,
        pad_id: int,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.feature_dim = feature_dim
        self.vocabulary_size = vocabulary_size

        self.embedding = nn.Embedding(
            vocabulary_size,
            embedding_dim,
            padding_idx=pad_id,
        )
        self.image_to_hidden = nn.Linear(feature_dim, hidden_dim)
        self.image_to_cell = nn.Linear(feature_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocabulary_size)

    def forward(
        self,
        image_features: torch.Tensor,
        decoder_input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return next-token logits with shape (batch, time, vocabulary_size)."""
        if image_features.ndim != 2 or image_features.shape[1] != self.feature_dim:
            raise ValueError(
                f"image_features must have shape (batch, {self.feature_dim})"
            )
        if decoder_input_ids.ndim != 2:
            raise ValueError("decoder_input_ids must have shape (batch, time)")
        if image_features.shape[0] != decoder_input_ids.shape[0]:
            raise ValueError("Image and caption batch sizes must match")

        hidden = torch.tanh(self.image_to_hidden(image_features)).unsqueeze(0)
        cell = torch.tanh(self.image_to_cell(image_features)).unsqueeze(0)

        token_embeddings = self.embedding(decoder_input_ids)
        sequence_outputs, _ = self.lstm(token_embeddings, (hidden, cell))

        return self.output(self.dropout(sequence_outputs))

    @torch.no_grad()
    def generate(
        self,
        image_features: torch.Tensor,
        start_id: int,
        end_id: int,
        max_length: int = 20,
    ) -> list[list[int]]:
        """Greedily generate IDs, excluding <start> and including <end>."""
        if image_features.ndim != 2 or image_features.shape[1] != self.feature_dim:
            raise ValueError(
                f"image_features must have shape (batch, {self.feature_dim})"
            )
        if max_length < 1:
            raise ValueError("max_length must be at least 1")

        hidden = torch.tanh(self.image_to_hidden(image_features)).unsqueeze(0)
        cell = torch.tanh(self.image_to_cell(image_features)).unsqueeze(0)

        batch_size = image_features.shape[0]
        current_ids = torch.full(
            (batch_size, 1),
            start_id,
            dtype=torch.long,
            device=image_features.device,
        )
        generated = [[] for _ in range(batch_size)]
        finished = [False] * batch_size

        for _ in range(max_length):
            embeddings = self.embedding(current_ids)
            outputs, (hidden, cell) = self.lstm(
                embeddings, (hidden, cell)
            )
            logits = self.output(outputs[:, -1, :])
            next_ids = logits.argmax(dim=-1)

            for index, token_id in enumerate(next_ids.tolist()):
                if not finished[index]:
                    generated[index].append(token_id)
                    finished[index] = token_id == end_id

            if all(finished):
                break
            current_ids = next_ids.unsqueeze(1)

        return generated