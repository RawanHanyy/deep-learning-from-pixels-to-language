"""Generate captions from a saved run and export validation predictions."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml
from datasets import load_dataset

from src.data.caption_processing import (
    apply_caption_cleaning,
    attach_cleaned_captions,
    build_caption_table,
)
from src.data.caption_vocab import CaptionVocabulary
from src.data.image_processing import image_to_tensor
from src.models.caption_decoder import CaptionDecoder
from src.models.checkpoint import load_encoder
from src.training.loaders import build_metadata, load_split_file
from src.training.utils import resolve_device


def predict_validation_image(
    run_dir: Path,
    image_index: int | None = None,
    device_name: str = "cpu",
) -> dict:
    """Reload a run and caption one image from its validation split."""
    config = yaml.safe_load(
        (run_dir / "config.yaml").read_text(encoding="utf-8")
    )
    device = resolve_device(device_name)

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

    encoder_path = Path(saved["encoder_checkpoint"])
    encoder, encoder_meta = load_encoder(
        encoder_path, map_location=device, freeze=True
    )
    encoder = encoder.to(device)
    encoder.eval()

    for key in ("image_size", "mean", "std"):
        if encoder_meta.get(key) != saved["encoder_meta"].get(key):
            raise ValueError(f"Encoder preprocessing mismatch: {key}")

    hf_train = load_dataset(config["data"]["hf_train"], split="train")
    _, val_indices = load_split_file(
        saved["split_file"], len(hf_train)
    )

    if image_index is None:
        image_index = val_indices[0]
    if image_index not in val_indices:
        raise ValueError(
            f"image_index {image_index} is not in the validation split"
        )

    record = hf_train[image_index]
    metadata = pd.DataFrame([{
        "image_index": image_index,
        "id": record["id"],
        "file_name": record["file_name"],
        "label": record["label"],
        "description": record["description"],
    }])
    caption_table = build_caption_table(metadata, "validation")
    cleaned_table = apply_caption_cleaning(caption_table)
    cleaned_metadata = attach_cleaned_captions(
        metadata, cleaned_table
    )
    references = cleaned_metadata.iloc[0]["description_cleaned"]

    image = image_to_tensor(
        record["image"],
        size=encoder_meta["image_size"],
        mean=encoder_meta["mean"],
        std=encoder_meta["std"],
        augment=False,
    ).unsqueeze(0).to(device)

    with torch.inference_mode():
        features = encoder(image)
        generated_ids = decoder.generate(
            features,
            start_id=vocabulary.token_to_id["<start>"],
            end_id=vocabulary.token_to_id["<end>"],
            max_length=config["validation"]["generation_max_length"],
        )[0]

    special_ids = {
        vocabulary.token_to_id["<pad>"],
        vocabulary.token_to_id["<start>"],
        vocabulary.token_to_id["<end>"],
    }
    words = [
        vocabulary.id_to_token[token_id]
        for token_id in generated_ids
        if token_id not in special_ids
    ]

    return {
        "run_name": saved["run_name"],
        "split": "validation",
        "image_index": image_index,
        "image_id": str(record["id"]),
        "caption": " ".join(words),
        "references": references,
    }


def predict_local_image(
    run_dir: Path,
    image_path: Path,
    device_name: str = "cpu",
    checkpoint_path: Path | None = None,
) -> dict:
    """Reload a run and generate a caption for one local image."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    config = yaml.safe_load(
        (run_dir / "config.yaml").read_text(encoding="utf-8")
    )
    device = resolve_device(device_name)

    saved = torch.load(
        checkpoint_path or run_dir / "best.pt",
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

    image = image_to_tensor(
        image_path,
        size=encoder_meta["image_size"],
        mean=encoder_meta["mean"],
        std=encoder_meta["std"],
        augment=False,
    ).unsqueeze(0).to(device)

    with torch.inference_mode():
        features = encoder(image)
        generated_ids = decoder.generate(
            features,
            start_id=vocabulary.token_to_id["<start>"],
            end_id=vocabulary.token_to_id["<end>"],
            max_length=config["validation"]["generation_max_length"],
        )[0]

    special_ids = {
        vocabulary.token_to_id["<pad>"],
        vocabulary.token_to_id["<start>"],
        vocabulary.token_to_id["<end>"],
    }
    words = [
        vocabulary.id_to_token[token_id]
        for token_id in generated_ids
        if token_id not in special_ids
    ]

    return {
        "run_name": saved["run_name"],
        "image_path": str(image_path),
        "caption": " ".join(words),
    }


def export_validation_predictions(
    run_dir: Path,
    output_path: Path,
    limit: int | None = None,
    device_name: str = "cpu",
) -> dict:
    """Write one prediction and all usable references per validation image."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")

    config = yaml.safe_load(
        (run_dir / "config.yaml").read_text(encoding="utf-8")
    )
    device = resolve_device(device_name)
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

    hf_train = load_dataset(config["data"]["hf_train"], split="train")
    _, val_indices = load_split_file(saved["split_file"], len(hf_train))
    if limit is not None:
        val_indices = val_indices[:limit]

    metadata = build_metadata(hf_train)
    val_metadata = metadata[
        metadata["image_index"].isin(val_indices)
    ].copy()
    caption_table = build_caption_table(val_metadata, "validation")
    cleaned_table = apply_caption_cleaning(caption_table)
    cleaned_metadata = attach_cleaned_captions(
        val_metadata, cleaned_table
    )
    rows = list(cleaned_metadata.itertuples(index=False))

    if len(rows) != len(val_indices):
        raise RuntimeError("Validation metadata count does not match split")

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
                hf_train[int(row.image_index)]["image"],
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
                raise ValueError(f"Duplicate image_id: {image_id}")

            words = [
                vocabulary.id_to_token[token_id]
                for token_id in sequence
                if token_id not in special_ids
            ]
            predictions[image_id] = {
                "image_id": image_id,
                "image_index": int(row.image_index),
                "split": "validation",
                "run_name": saved["run_name"],
                "prediction": " ".join(words),
                "references": list(row.description_cleaned),
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--image-index", type=int, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--export-validation", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.image is not None:
        if (
            args.export_validation
            or args.image_index is not None
            or args.limit is not None
            or args.output is not None
        ):
            parser.error("--image cannot be combined with validation options")

        result = predict_local_image(
            args.run_dir,
            args.image,
            device_name=args.device,
        )
        print("run:", result["run_name"])
        print("image:", result["image_path"])
        print("generated:", result["caption"])
        return

    if args.export_validation:
        output_path = args.output or args.run_dir / (
            "predictions_val_preview.json"
            if args.limit is not None
            else "predictions_val.json"
        )
        predictions = export_validation_predictions(
            args.run_dir,
            output_path,
            limit=args.limit,
            device_name=args.device,
        )
        first_id = next(iter(predictions))
        print("exported:", len(predictions))
        print("output:", output_path)
        print("first image ID:", first_id)
        print("first prediction:", predictions[first_id]["prediction"])
        return

    result = predict_validation_image(
        args.run_dir,
        image_index=args.image_index,
        device_name=args.device,
    )
    print("run:", result["run_name"])
    print("split:", result["split"])
    print("image index:", result["image_index"])
    print("image ID:", result["image_id"])
    print("generated:", result["caption"])
    print("references:")
    for reference in result["references"]:
        print(" -", reference)


if __name__ == "__main__":
    main()