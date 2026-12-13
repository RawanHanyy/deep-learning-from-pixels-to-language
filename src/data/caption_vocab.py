"""Tokenization and a saveable vocabulary for CUB captions."""

import json
import re
from collections import Counter
from pathlib import Path


SPECIAL_TOKENS = ("<pad>", "<start>", "<end>", "<unk>")
TOKEN_PATTERN = re.compile(r"\b\w+(?:['’]\w+)*\b", re.UNICODE)


def tokenize(caption: str) -> list[str]:
    """Lowercase a cleaned caption and split it into word tokens."""
    if not isinstance(caption, str):
        raise TypeError("caption must be a string")
    return TOKEN_PATTERN.findall(caption.casefold())


class CaptionVocabulary:
    """A fixed mapping between caption tokens and integer IDs."""

    def __init__(self, tokens: list[str]):
        if tokens[: len(SPECIAL_TOKENS)] != list(SPECIAL_TOKENS):
            raise ValueError("Vocabulary must begin with the special tokens")
        if len(tokens) != len(set(tokens)):
            raise ValueError("Vocabulary contains duplicate tokens")

        self.id_to_token = list(tokens)
        self.token_to_id = {
            token: index for index, token in enumerate(self.id_to_token)
        }

    @classmethod
    def from_captions(
        cls, training_captions: list[str], min_frequency: int = 1
    ) -> "CaptionVocabulary":
        """Build a vocabulary using cleaned training captions only."""
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")

        counts = Counter(
            token
            for caption in training_captions
            for token in tokenize(caption)
        )

        # Frequency first, then alphabetical order to break ties consistently.
        words = sorted(
            (
                token
                for token, count in counts.items()
                if count >= min_frequency and token not in SPECIAL_TOKENS
            ),
            key=lambda token: (-counts[token], token),
        )
        return cls([*SPECIAL_TOKENS, *words])

    def __len__(self) -> int:
        return len(self.id_to_token)

    def encode(self, caption: str) -> list[int]:
        """Add start/end IDs and map unseen words to <unk>."""
        unk_id = self.token_to_id["<unk>"]
        return [
            self.token_to_id["<start>"],
            *(self.token_to_id.get(token, unk_id) for token in tokenize(caption)),
            self.token_to_id["<end>"],
        ]

    def save(self, path: str | Path) -> None:
        """Save the exact ID order for later inference."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"tokens": self.id_to_token}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CaptionVocabulary":
        """Restore the same token-to-ID mapping from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["tokens"])