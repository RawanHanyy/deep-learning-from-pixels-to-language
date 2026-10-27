import pandas as pd
"""Reusable caption-processing utilities for CUB-200-2011."""


def extract_captions(description: str) -> list[str]:
    """
    Split a multiline description into individual captions.

    Empty lines are discarded and surrounding whitespace
    is removed. Original sentence content is otherwise
    preserved.
    """
    if not isinstance(description, str):
        return []

    return [
        caption.strip()
        for caption in description.splitlines()
        if caption.strip()
    ]


def build_caption_table(metadata, split_name):
    """
    Convert image-level descriptions into a table
    containing one row per caption.

    metadata must contain:
    image_index, id, file_name, label, description.
    """
    
    required = {
        "image_index",
        "id",
        "file_name",
        "label",
        "description",
    }

    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing)}"
        )

    rows = []

    for record in metadata.itertuples(index=False):
        captions = extract_captions(record.description)

        for caption_number, caption in enumerate(
            captions, start=1
        ):
            rows.append({
                "split": split_name,
                "image_index": int(record.image_index),
                "image_id": str(record.id),
                "file_name": record.file_name,
                "label": record.label,
                "caption_number": caption_number,
                "caption_original": caption,
                "has_replacement_character": "\ufffd" in caption
            })

    return pd.DataFrame(rows)


# Only add corrections after manual verification.
# Key: (image_id, caption_number)
MANUAL_CAPTION_CORRECTIONS = {}


def clean_caption_record(row):
    """
    Clean one caption record while preserving
    the original text.

    Returns:
        caption_cleaned
        cleaning_action
        is_usable
    """
    original = row["caption_original"]

    key = (
        str(row["image_id"]),
        int(row["caption_number"])
    )

    # Case 1: An approved manual correction
    if key in MANUAL_CAPTION_CORRECTIONS:
        corrected = MANUAL_CAPTION_CORRECTIONS[key]
        corrected = " ".join(corrected.split())

        if not corrected or "\ufffd" in corrected:
            raise ValueError(
                f"Invalid manual correction: {key}"
            )

        return pd.Series({
            "caption_cleaned": corrected,
            "cleaning_action": "manually_verified",
            "is_usable": True
        })

    # Case 2: Unresolved corrupted caption
    if "\ufffd" in original:
        return pd.Series({
            "caption_cleaned": None,
            "cleaning_action": "excluded_unresolved_corruption",
            "is_usable": False
        })

    # Case 3: Normal caption
    cleaned = " ".join(original.split())

    return pd.Series({
        "caption_cleaned": cleaned,
        "cleaning_action": "whitespace_normalization",
        "is_usable": bool(cleaned)
    })


def apply_caption_cleaning(captions):
    """
    Apply caption cleaning to an entire DataFrame.

    Keeps the original caption information and adds:
    - caption_cleaned
    - cleaning_action
    - is_usable
    """

    required = {
        "image_id",
        "caption_number",
        "caption_original",
    }

    missing = required - set(captions.columns)

    if missing:
        raise ValueError(
            f"Missing caption columns: {sorted(missing)}"
        )

    cleaning_columns = {
        "caption_cleaned",
        "cleaning_action",
        "is_usable",
    }

    already_present = cleaning_columns & set(captions.columns)

    if already_present:
        raise ValueError(
            "Caption table is already cleaned. "
            "Rebuild the original caption table before cleaning again."
        )




    result = captions.copy()

    cleaned = result.apply(
        clean_caption_record,
        axis=1
    )

    return pd.concat(
        [result, cleaned],
        axis=1
    )


def attach_cleaned_captions(metadata, captions):
    """
    Attach usable cleaned captions to their original images.

    Each image gets a list of cleaned captions, ordered
    by caption_number. Original descriptions are preserved.
    """

    required_metadata = {"image_index", "description"}
    required_captions = {
        "image_index",
        "caption_number",
        "caption_cleaned",
        "is_usable",
    }

    missing_metadata = required_metadata - set(metadata.columns)
    missing_captions = required_captions - set(captions.columns)

    if missing_metadata or missing_captions:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing_metadata)}; "
            f"missing caption columns: {sorted(missing_captions)}"
        )

    if metadata["image_index"].isna().any():
        raise ValueError("Missing image_index in metadata")

    if metadata["image_index"].duplicated().any():
        raise ValueError("Duplicate image_index in metadata")

    if captions["image_index"].isna().any():
        raise ValueError("Missing image_index in captions")

    unknown = set(captions["image_index"]) - set(metadata["image_index"])

    if unknown:
        raise ValueError(
            f"Caption records reference unknown image indexes: {sorted(unknown)}"
        )

    usable = captions[
        captions["is_usable"]
        & captions["caption_cleaned"].notna()
    ].copy()

    usable = usable.sort_values(
        ["image_index", "caption_number"]
    )

    grouped = (
        usable.groupby("image_index")["caption_cleaned"]
        .agg(list)
        .to_dict()
    )

    result = metadata.copy()

    result["description_original"] = result["description"]

    result["description_cleaned"] = [
        grouped.get(int(index), [])
        for index in result["image_index"]
    ]

    return result
