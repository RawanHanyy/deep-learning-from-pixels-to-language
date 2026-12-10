"""Caption training using cached features from a frozen Phase 1 encoder."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.data.caption_batches import CaptionExampleDataset
from src.data.caption_processing import (
    apply_caption_cleaning,
    attach_cleaned_captions,
    build_caption_table,
)
from src.data.caption_vocab import CaptionVocabulary
from src.data.datasets import CUBCaptionDataset
from src.models.caption_decoder import CaptionDecoder
from src.models.checkpoint import load_encoder
from src.training.config import TrackingConfig, flatten
from src.training.loaders import build_metadata, load_split_file
from src.training.tracking import build_tracker
from src.training.utils import atomic_save, resolve_device, set_seed, unique_dir


def overfit_caption_batch(
    encoder: nn.Module,
    decoder: nn.Module,
    batch: dict,
    vocabulary: CaptionVocabulary,
    steps: int = 200,
    learning_rate: float = 0.02,
    device: str = "cpu",
) -> dict:
    """Train only the decoder on one small batch."""
    if steps < 1:
        raise ValueError("steps must be at least 1")

    encoder = encoder.to(device)
    encoder.requires_grad_(False)
    encoder.eval()
    decoder = decoder.to(device)

    images = batch["images"].to(device)
    inputs = batch["decoder_input_ids"].to(device)
    targets = batch["target_ids"].to(device)

    with torch.no_grad():
        image_features = encoder(images)

    pad_id = vocabulary.token_to_id["<pad>"]
    start_id = vocabulary.token_to_id["<start>"]
    end_id = vocabulary.token_to_id["<end>"]
    loss_function = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=learning_rate)

    def caption_loss() -> torch.Tensor:
        logits = decoder(image_features, inputs)
        return loss_function(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
        )

    decoder.eval()
    with torch.no_grad():
        loss_before = caption_loss().item()

    decoder.train()
    decoder_received_gradients = False

    for _ in range(steps):
        optimizer.zero_grad()
        loss = caption_loss()
        loss.backward()

        if any(
            parameter.grad is not None
            and parameter.grad.abs().sum().item() > 0
            for parameter in decoder.parameters()
        ):
            decoder_received_gradients = True

        optimizer.step()

    decoder.eval()
    with torch.no_grad():
        loss_after = caption_loss().item()
        generated_ids = decoder.generate(
            image_features,
            start_id=start_id,
            end_id=end_id,
            max_length=targets.shape[1] + 3,
        )

    generated_text = []
    for sequence in generated_ids:
        words = [
            vocabulary.id_to_token[token_id]
            for token_id in sequence
            if token_id not in (pad_id, start_id, end_id)
        ]
        generated_text.append(" ".join(words))

    return {
        "loss_before": loss_before,
        "loss_after": loss_after,
        "generated_text": generated_text,
        "references": batch["references"],
        "image_ids": batch["image_ids"],
        "decoder_received_gradients": decoder_received_gradients,
        "encoder_frozen": all(
            not parameter.requires_grad for parameter in encoder.parameters()
        ),
        "encoder_in_eval_mode": not encoder.training,
        "encoder_has_no_gradients": all(
            parameter.grad is None for parameter in encoder.parameters()
        ),
    }


def build_caption_data(
    config: dict,
    encoder_meta: dict,
    hf_train=None,
) -> tuple[DataLoader, DataLoader, CaptionVocabulary]:
    """Prepare caption examples using Phase 1 cleaning and image splits."""
    if config["data"]["augmentation"] != "none":
        raise ValueError("Cached features require augmentation: none")

    if hf_train is None:
        from datasets import load_dataset

        hf_train = load_dataset(config["data"]["hf_train"], split="train")

    metadata = build_metadata(hf_train)
    caption_table = build_caption_table(metadata, "hf_train")
    cleaned_table = apply_caption_cleaning(caption_table)
    metadata = attach_cleaned_captions(metadata, cleaned_table)
    by_index = metadata.set_index("image_index")

    train_indices, val_indices = load_split_file(
        config["data"]["split_file"], len(hf_train)
    )
    train_indices = [
        index for index in train_indices
        if by_index.at[index, "description_cleaned"]
    ]
    val_indices = [
        index for index in val_indices
        if by_index.at[index, "description_cleaned"]
    ]

    training_captions = [
        caption
        for index in train_indices
        for caption in by_index.at[index, "description_cleaned"]
    ]
    vocabulary = CaptionVocabulary.from_captions(
        training_captions,
        min_frequency=config["data"]["vocabulary_min_frequency"],
    )

    image_settings = {
        "size": encoder_meta["image_size"],
        "mean": encoder_meta["mean"],
        "std": encoder_meta["std"],
        "augment": False,
    }
    train_images = CUBCaptionDataset(
        hf_train, metadata, image_indices=train_indices, **image_settings
    )
    val_images = CUBCaptionDataset(
        hf_train, metadata, image_indices=val_indices, **image_settings
    )

    # These datasets preserve each caption's image position and references.
    train_examples = CaptionExampleDataset(train_images, vocabulary)
    val_examples = CaptionExampleDataset(val_images, vocabulary)
    return train_examples, val_examples, vocabulary


class CachedCaptionDataset(Dataset):
    """Pair precomputed image features with encoded captions."""

    def __init__(
        self,
        caption_examples: CaptionExampleDataset,
        features: torch.Tensor,
    ):
        self.features = features
        self.records = []
        image_dataset = caption_examples.image_dataset
        vocabulary = caption_examples.vocabulary

        for image_position, caption_position in caption_examples.examples:
            if image_position >= len(features):
                continue

            image_index = image_dataset.image_indices[image_position]
            row = image_dataset.metadata.loc[image_index]
            references = row["description_cleaned"]
            token_ids = vocabulary.encode(references[caption_position])

            self.records.append({
                "image_position": image_position,
                "decoder_input_ids": torch.tensor(
                    token_ids[:-1], dtype=torch.long
                ),
                "target_ids": torch.tensor(
                    token_ids[1:], dtype=torch.long
                ),
                "image_id": str(row["id"]),
                "references": references,
            })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        return {
            "features": self.features[record["image_position"]],
            "decoder_input_ids": record["decoder_input_ids"],
            "target_ids": record["target_ids"],
            "image_id": record["image_id"],
            "references": record["references"],
        }


def collate_cached_captions(batch: list[dict], pad_id: int) -> dict:
    """Pad caption IDs while stacking their cached image features."""
    return {
        "features": torch.stack([item["features"] for item in batch]),
        "decoder_input_ids": pad_sequence(
            [item["decoder_input_ids"] for item in batch],
            batch_first=True,
            padding_value=pad_id,
        ),
        "target_ids": pad_sequence(
            [item["target_ids"] for item in batch],
            batch_first=True,
            padding_value=pad_id,
        ),
        "image_ids": [item["image_id"] for item in batch],
        "references": [item["references"] for item in batch],
    }


def precompute_features(
    caption_examples: CaptionExampleDataset,
    encoder: nn.Module,
    device: torch.device,
    batch_size: int,
    max_images: int | None = None,
) -> CachedCaptionDataset:
    """Run each selected image through the frozen encoder once."""
    image_dataset = caption_examples.image_dataset
    image_count = len(image_dataset)
    if max_images is not None:
        image_count = min(image_count, max_images)

    feature_blocks = []
    encoder.eval()

    for start in range(0, image_count, batch_size):
        stop = min(start + batch_size, image_count)
        samples = [image_dataset[position] for position in range(start, stop)]
        images = torch.stack([sample["image"] for sample in samples]).to(device)

        with torch.inference_mode():
            block = encoder(images).cpu()
        feature_blocks.append(block)

        if stop % 512 == 0 or stop == image_count:
            print(f"  encoded {stop}/{image_count} images", flush=True)

    if not feature_blocks:
        raise ValueError("No usable images to encode")

    features = torch.cat(feature_blocks, dim=0)
    return CachedCaptionDataset(caption_examples, features)


def make_feature_loader(
    dataset: CachedCaptionDataset,
    config: dict,
    pad_id: int,
    shuffle: bool,
) -> DataLoader:
    generator = torch.Generator().manual_seed(config["train"]["seed"])
    return DataLoader(
        dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=shuffle,
        num_workers=config["data"]["num_workers"],
        collate_fn=partial(collate_cached_captions, pad_id=pad_id),
        generator=generator,
    )


def run_epoch(
    decoder: CaptionDecoder,
    loader: DataLoader,
    pad_id: int,
    device: torch.device,
    optimizer=None,
    grad_clip: float | None = None,
    max_batches: int | None = None,
) -> float:
    """Return cross-entropy averaged over non-padding target tokens."""
    training = optimizer is not None
    decoder.train(training)
    total_loss = 0.0
    total_tokens = 0

    for batch_number, batch in enumerate(loader):
        if max_batches is not None and batch_number >= max_batches:
            break

        features = batch["features"].to(device)
        inputs = batch["decoder_input_ids"].to(device)
        targets = batch["target_ids"].to(device)

        with torch.set_grad_enabled(training):
            logits = decoder(features, inputs)
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=pad_id,
                reduction="sum",
            )
            token_count = targets.ne(pad_id).sum()
            loss = loss_sum / token_count

            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(decoder.parameters(), grad_clip)
                optimizer.step()

        total_loss += loss_sum.detach().item()
        total_tokens += token_count.item()

    if total_tokens == 0:
        raise ValueError("No caption targets were processed")
    return total_loss / total_tokens


def run_caption_training(
    config_path: str | Path,
    smoke_batches: int | None = None,
) -> Path:
    """Train the decoder and save the validation-selected checkpoint."""
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if config["task"] != "captioning":
        raise ValueError("Config task must be captioning")
    if config["train"]["optimizer"] != "adamw":
        raise ValueError("This baseline supports optimizer: adamw")
    if config["validation"]["checkpoint_metric"] != "token_loss":
        raise ValueError("Checkpoint metric must be token_loss")
    if config["validation"]["mode"] != "min":
        raise ValueError("Checkpoint mode must be min")
    if smoke_batches is not None and smoke_batches < 1:
        raise ValueError("smoke_batches must be at least 1")

    set_seed(config["train"]["seed"])
    device = resolve_device(config["train"]["device"])
    encoder_path = Path(config["encoder_checkpoint"])
    if not encoder_path.is_file():
        raise FileNotFoundError(f"Encoder checkpoint not found: {encoder_path}")

    encoder, encoder_meta = load_encoder(
        encoder_path, map_location=device, freeze=True
    )
    encoder = encoder.to(device)
    encoder.requires_grad_(False)
    encoder.eval()

    print("device:", device, flush=True)
    print("loading and cleaning CUB train captions...", flush=True)
    train_examples, val_examples, vocabulary = build_caption_data(
        config, encoder_meta
    )
    print(
        "caption examples:",
        len(train_examples), "train,",
        len(val_examples), "validation",
        flush=True,
    )
    print("vocabulary size:", len(vocabulary), flush=True)

    batch_size = config["data"]["batch_size"]
    smoke_images = (
        smoke_batches * batch_size if smoke_batches is not None else None
    )

    print("precomputing training image features...", flush=True)
    train_cached = precompute_features(
        train_examples, encoder, device, batch_size, max_images=smoke_images
    )
    print("precomputing validation image features...", flush=True)
    val_cached = precompute_features(
        val_examples, encoder, device, batch_size, max_images=smoke_images
    )
    print(
        "cached caption examples:",
        len(train_cached), "train,",
        len(val_cached), "validation",
        flush=True,
    )

    # The decoder now uses cached vectors; the encoder is no longer needed.
    del encoder

    pad_id = vocabulary.token_to_id["<pad>"]
    train_loader = make_feature_loader(
        train_cached, config, pad_id, shuffle=True
    )
    val_loader = make_feature_loader(
        val_cached, config, pad_id, shuffle=False
    )

    decoder_config = {
        "feature_dim": train_cached.features.shape[1],
        "vocabulary_size": len(vocabulary),
        "pad_id": pad_id,
        "embedding_dim": config["model"]["embedding_dim"],
        "hidden_dim": config["model"]["hidden_dim"],
        "dropout": config["model"]["dropout"],
    }
    decoder = CaptionDecoder(**decoder_config).to(device)
    optimizer = torch.optim.AdamW(
        decoder.parameters(),
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"],
    )

    run_name = config["name"] + ("_smoke" if smoke_batches else "")
    run_dir = unique_dir(Path(config["output_dir"]), run_name)
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    vocabulary.save(run_dir / "vocab.json")

    tracker = build_tracker(
        TrackingConfig(**config["tracking"]),
        run_name=run_dir.name,
        tags={"task": "captioning", "encoder": "resnet50"},
    )
    tracker.log_params(flatten(config))
    tracker.log_params({
        "vocabulary_size": len(vocabulary),
        "encoder_feature_dim": decoder_config["feature_dim"],
        "train_caption_examples": len(train_cached),
        "val_caption_examples": len(val_cached),
        "device_used": str(device),
    })

    best_val_loss = float("inf")
    history = []
    epochs = 1 if smoke_batches else config["train"]["epochs"]

    try:
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(
                decoder, train_loader, pad_id, device,
                optimizer=optimizer,
                grad_clip=config["train"]["grad_clip"],
                max_batches=smoke_batches,
            )
            val_loss = run_epoch(
                decoder, val_loader, pad_id, device,
                max_batches=smoke_batches,
            )

            history.append({
                "epoch": epoch,
                "train_token_loss": train_loss,
                "val_token_loss": val_loss,
            })
            tracker.log_metrics(
                {
                    "train_token_loss": train_loss,
                    "val_token_loss": val_loss,
                },
                step=epoch,
            )
            print(
                f"epoch {epoch}/{epochs}: "
                f"train token loss={train_loss:.4f}, "
                f"val token loss={val_loss:.4f}",
                flush=True,
            )

            checkpoint = {
                "decoder_state": decoder.state_dict(),
                "decoder_config": decoder_config,
                "encoder_checkpoint": str(encoder_path),
                "encoder_meta": encoder_meta,
                "vocabulary_file": "vocab.json",
                "split_file": config["data"]["split_file"],
                "epoch": epoch,
                "val_token_loss": val_loss,
                "run_name": run_dir.name,
            }
            atomic_save(checkpoint, run_dir / "last.pt")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                atomic_save(checkpoint, run_dir / "best.pt")
                print("  saved best.pt", flush=True)

        (run_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        for filename in ("config.yaml", "vocab.json", "history.json", "best.pt"):
            tracker.log_artifact(run_dir / filename)
        tracker.end("FINISHED")
    except BaseException:
        tracker.end("FAILED")
        raise

    print("run directory:", run_dir, flush=True)
    print("best validation token loss:", round(best_val_loss, 4), flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--smoke-batches",
        type=int,
        default=None,
        help="Use a few images and run one short epoch",
    )
    args = parser.parse_args()
    run_caption_training(args.config, smoke_batches=args.smoke_batches)


if __name__ == "__main__":
    main()