"""Check that teammate 1's data files expose exactly what the scratch-CNN code imports.

    python scripts/check_data_contract.py
"""
import importlib
import inspect
import sys

sys.path.insert(0, ".")
CONTRACT = {
    "src.data.image_processing": ["IMAGE_SIZE", "image_to_tensor",
                                  "DEFAULT_AUGMENTATION", "CONSERVATIVE_AUGMENTATION"],
    "src.data.caption_processing": ["build_caption_table", "apply_caption_cleaning",
                                    "attach_cleaned_captions", "extract_captions"],
}
IMAGE_TO_TENSOR_ARGS = {"size", "augment", "captions", "mean", "std", "aug_config"}

problems = []
for module, names in CONTRACT.items():
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        problems.append(f"{module}: cannot import ({exc})")
        continue
    for name in names:
        if not hasattr(mod, name):
            problems.append(f"{module}.{name} is missing")
if not problems:
    from src.data.image_processing import image_to_tensor
    missing = IMAGE_TO_TENSOR_ARGS - set(inspect.signature(image_to_tensor).parameters)
    if missing:
        problems.append(f"image_to_tensor lacks parameters: {sorted(missing)}")
print("\n".join(problems) if problems else "data contract OK")
sys.exit(1 if problems else 0)
