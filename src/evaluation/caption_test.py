"""Export official CUB test predictions or compute test token loss."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from datasets import load_dataset

from src.data.caption_batches import CaptionExampleDataset
from src.data.caption_processing import (
    apply_caption_cleaning,
    attach_cleaned_captions,
    build_caption_table,
)
from src.data.caption_vocab import CaptionVocabulary
from src.data.datasets import CUBCaptionDataset
from src.data.image_processing import image_to_tensor
from src.models.caption_decoder import CaptionDecoder
from src.models.checkpoint import load_encoder
from src.training.captioning import (
    make_feature_loader,
    precompute_features,
    run_epoch,
)
from src.training.loaders import build_metadata
from src.training.utils import resolve_device


TEST_DATASET = "Multimodal-Fatima/CUB_test"


def load_saved_models(run_dir: Path, device: torch.device):
    """Load the fixed best checkpoint, vocabulary, and frozen encoder."""
    config = yaml.safe_load(
        (run_dir / "config.yaml").read_text(encoding="utf-8")
    )
    saved = torch.load(
        run_dir / "best.pt",
        map_location=device,
        weights_only=False,
    )
    vocabulary = CaptionVocabulary.load(
        run_dir / saved["vocabulary_file"]
    )

    decoder_config = saved["decoder_config"]
    if len(vocabulary) != decoder_config["vocabulary_size"]:
        raise ValueError("Saved vocabulary and decoder size do not match")

    decoder = CaptionDecoder(**decoder_config).to(device)
    decoder.load_state_dict(saved["decoder_state"])
    decoder.eval()

    encoder, encoder_meta = load_encoder(
        saved["encoder_checkpoint"],
        map_location=device,
        freeze=True,
    )
    encoder = encoder.to(device)
    encoder.eval()

    for key in ("image_size", "mean", "std"):
        if encoder_meta.get(key) != saved["encoder_meta"].get(key):
            raise ValueError(f"Encoder preprocessing mismatch: {key}")

    return config, saved, vocabulary, encoder, encoder_meta, decoder


def load_cleaned_test_data():
    """Load official test images and attach usable Phase 1 captions."""
    print("loading official CUB test dataset...", flush=True)
    hf_test = load_dataset(TEST_DATASET, split="test")
    metadata = build_metadata(hf_test)
    caption_table = build_caption_table(metadata, "test")
    cleaned_table = apply_caption_cleaning(caption_table)
    cleaned_metadata = attach_cleaned_captions(
        metadata, cleaned_table
    )
    return hf_test, cleaned_metadata


def export_test_predictions(
    run_dir: Path,
    output_path: Path,
    device_name: str = "cpu",
) -> int:
    """Write one generated caption per official test image."""
    device = resolve_device(device_name)
    (
        config,
        saved,
        vocabulary,
        encoder,
        encoder_meta,
        decoder,
    ) = load_saved_models(run_dir, device)
    hf_test, cleaned_metadata = load_cleaned_test_data()

    rows = list(cleaned_metadata.itertuples(index=False))
    special_ids = {
        vocabulary.token_to_id["<pad>"],
        vocabulary.token_to_id["<start>"],
        vocabulary.token_to_id["<end>"],
    }
    predictions = {}
    batch_size = config["data"]["batch_size"]

    for offset in range(0, len(rows), batch_size):
        group = rows[offset:offset + batch_size]
        images = torch.stack([
            image_to_tensor(
                hf_test[int(row.image_index)]["image"],
                size=encoder_meta["image_size"],
                mean=encoder_meta["mean"],
                std=encoder_meta["std"],
                augment=False,
            )
            for row in group
        ]).to(device)

        with torch.inference_mode():
            features = encoder(images)
            sequences = decoder.generate(
                features,
                start_id=vocabulary.token_to_id["<start>"],
                end_id=vocabulary.token_to_id["<end>"],
                max_length=config["validation"]["generation_max_length"],
            )

        for row, sequence in zip(group, sequences, strict=True):
            image_id = str(row.id)
            if image_id in predictions:
                raise ValueError(f"Duplicate test image_id: {image_id}")

            words = [
                vocabulary.id_to_token[token_id]
                for token_id in sequence
                if token_id not in special_ids
            ]
            predictions[image_id] = {
                "image_id": image_id,
                "image_index": int(row.image_index),
                "split": "test",
                "dataset": TEST_DATASET,
                "run_name": saved["run_name"],
                "checkpoint_epoch": saved["epoch"],
                "prediction": " ".join(words),
                "references": list(row.description_cleaned),
            }

        print(
            f"predicted {min(offset + batch_size, len(rows))}/{len(rows)} images",
            end="\r",
            flush=True,
        )

    if len(predictions) != len(hf_test):
        raise RuntimeError("Test prediction count does not match image count")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)

    print()
    return len(predictions)


def compute_test_token_loss(
    run_dir: Path,
    device_name: str = "cpu",
) -> dict:
    """Measure teacher-forced test loss without updating model weights."""
    device = resolve_device(device_name)
    (
        config,
        saved,
        vocabulary,
        encoder,
        encoder_meta,
        decoder,
    ) = load_saved_models(run_dir, device)
    hf_test, cleaned_metadata = load_cleaned_test_data()

    by_index = cleaned_metadata.set_index("image_index")
    usable_indices = [
        int(index)
        for index in cleaned_metadata["image_index"]
        if by_index.at[index, "description_cleaned"]
    ]

    test_images = CUBCaptionDataset(
        hf_test,
        cleaned_metadata,
        image_indices=usable_indices,
        size=encoder_meta["image_size"],
        mean=encoder_meta["mean"],
        std=encoder_meta["std"],
        augment=False,
    )
    test_examples = CaptionExampleDataset(test_images, vocabulary)

    print("precomputing test image features...", flush=True)
    cached = precompute_features(
        test_examples,
        encoder,
        device,
        batch_size=config["data"]["batch_size"],
    )
    loader = make_feature_loader(
        cached,
        config,
        pad_id=vocabulary.token_to_id["<pad>"],
        shuffle=False,
    )

    # Without an optimizer, run_epoch evaluates only; no weights update.
    test_loss = run_epoch(
        decoder,
        loader,
        pad_id=vocabulary.token_to_id["<pad>"],
        device=device,
    )

    metrics = {
        "run_name": saved["run_name"],
        "split": "test",
        "dataset": TEST_DATASET,
        "checkpoint_epoch": saved["epoch"],
        "validation_token_loss_at_selection": saved["val_token_loss"],
        "test_token_loss": test_loss,
        "test_images": len(test_images),
        "test_caption_examples": len(cached),
    }
    output_path = run_dir / "metrics_test.json"
    temporary_path = output_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--loss",
        action="store_true",
        help="Compute teacher-forced test token loss",
    )
    args = parser.parse_args()

    if args.loss:
        metrics = compute_test_token_loss(
            args.run_dir,
            device_name=args.device,
        )
        print("test images:", metrics["test_images"])
        print("test caption examples:", metrics["test_caption_examples"])
        print("test token loss:", round(metrics["test_token_loss"], 4))
        print("metrics file:", args.run_dir / "metrics_test.json")
        return

    output_path = args.run_dir / "predictions_test.json"
    count = export_test_predictions(
        args.run_dir,
        output_path,
        device_name=args.device,
    )
    print("exported test images:", count)
    print("output:", output_path)


if __name__ == "__main__":
    main()