"""Image-caption examples and padded batches for caption training."""

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.data.caption_vocab import CaptionVocabulary


class CaptionExampleDataset(Dataset):
    """Make one example for each usable caption in a CUBCaptionDataset."""

    def __init__(
        self,
        image_dataset: Dataset,
        vocabulary: CaptionVocabulary,
    ):
        self.image_dataset = image_dataset
        self.vocabulary = vocabulary
        self.examples = []

        # image_indices already belongs to one Phase 1 split.
        for image_position, image_index in enumerate(image_dataset.image_indices):
            captions = image_dataset.metadata.loc[
                image_index, "description_cleaned"
            ]
            for caption_position in range(len(captions)):
                self.examples.append((image_position, caption_position))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        image_position, caption_position = self.examples[index]
        image_sample = self.image_dataset[image_position]

        references = image_sample["captions"]
        caption = references[caption_position]
        token_ids = self.vocabulary.encode(caption)

        return {
            "image": image_sample["image"],
            "decoder_input_ids": torch.tensor(
                token_ids[:-1], dtype=torch.long
            ),
            "target_ids": torch.tensor(
                token_ids[1:], dtype=torch.long
            ),
            "image_id": image_sample["image_id"],
            "image_index": image_sample["image_index"],
            "references": list(references),
        }


def collate_caption_batch(batch: list[dict], pad_id: int) -> dict:
    """Stack images and pad decoder sequences to the longest in the batch."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    inputs = pad_sequence(
        [item["decoder_input_ids"] for item in batch],
        batch_first=True,
        padding_value=pad_id,
    )
    targets = pad_sequence(
        [item["target_ids"] for item in batch],
        batch_first=True,
        padding_value=pad_id,
    )

    return {
        "images": torch.stack([item["image"] for item in batch]),
        "decoder_input_ids": inputs,
        "target_ids": targets,
        "target_is_padding": targets.eq(pad_id),
        "image_ids": [item["image_id"] for item in batch],
        "image_indices": torch.tensor(
            [item["image_index"] for item in batch], dtype=torch.long
        ),
        "references": [item["references"] for item in batch],
    }