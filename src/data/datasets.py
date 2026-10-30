"""PyTorch datasets for CUB-200-2011."""

from numbers import Integral
import torch

from src.data.image_processing import (
    IMAGE_SIZE,
    image_to_tensor,
)


class CUBCaptionDataset(torch.utils.data.Dataset):
    """
    Return each bird image with its class label
    and cleaned reference captions.
    """

    def __init__(
        self,
        hf_dataset,
        metadata,
        image_indices=None,
        augment=False,
        aug_config=None,
        size=IMAGE_SIZE,
        mean=None,
        std=None,
    ):
        self.hf_dataset = hf_dataset

        required = {
            "image_index",
            "description_cleaned",
            "id",
            "label",
        }

        missing = required - set(metadata.columns)

        if missing:
            raise ValueError(
                f"Missing metadata columns: {missing}"
            )

        if metadata["image_index"].isna().any():
            raise ValueError(
                "image_index cannot contain missing values"
            )

        if metadata["image_index"].duplicated().any():
            raise ValueError(
                "Duplicate image_index values found in metadata"
            )
        
        for index in metadata["image_index"]:
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise TypeError(
                    f"Metadata image_index must be an integer, got {index!r}"
                )

        self.metadata = metadata.set_index(
            "image_index", drop=False
        )


        selected_indices = (
            list(self.metadata.index)
            if image_indices is None
            else list(image_indices)
        )

        for index in selected_indices:
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise TypeError(
                    f"image_index must be an integer, got {index!r}"
                )

        self.image_indices = [
            int(index) for index in selected_indices
        ]


        self.augment = augment
        self.aug_config = aug_config
        self.size = size
        self.mean = mean
        self.std = std

        for index in self.image_indices:
            if index not in self.metadata.index:
                raise ValueError(
                    f"Unknown image_index: {index}"
                )

            if index < 0 or index >= len(self.hf_dataset):
                raise ValueError(
                    f"image_index {index} is outside dataset bounds"
                )
        
        for index in self.image_indices:
            captions = self.metadata.loc[
                index, "description_cleaned"
            ]

            if not isinstance(captions, list):
                raise TypeError(
                    f"Captions for image_index {index} must be a list"
                )

            if not captions:
                raise ValueError(
                    f"No usable captions for image_index {index}"
                )

            if not all(
                isinstance(caption, str) and caption.strip()
                for caption in captions
            ):
                raise ValueError(
                    f"Invalid cleaned captions for image_index {index}"
                )
    

    def __len__(self):
        return len(self.image_indices)

    def __getitem__(self, item):
        image_index = self.image_indices[item]
        row = self.metadata.loc[image_index]

        captions = row["description_cleaned"]

        if not isinstance(captions, list):
            raise TypeError(
                "description_cleaned must be a list"
            )

        
        if not captions:
            raise ValueError(
                f"No usable captions for image_index {image_index}"
            )

        if not all(
            isinstance(caption, str) and caption.strip()
            for caption in captions
        ):
            raise ValueError(
                f"Invalid cleaned captions for image_index {image_index}"
            )

        image_tensor = image_to_tensor(
            self.hf_dataset[image_index]["image"],
            size=self.size,
            augment=self.augment,
            captions=captions,
            mean=self.mean,
            std=self.std,
            aug_config=self.aug_config,
        )

        return {
            "image": image_tensor,
            "captions": captions,
            "image_id": str(row["id"]),
            "label": int(row["label"]),
            "image_index": image_index,
        }
