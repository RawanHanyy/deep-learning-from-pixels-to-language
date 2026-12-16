"""OPTIONAL open-source reference: zero-shot BLIP captioner.

Needs ``pip install transformers`` and internet access for the weights, so it
runs on a teammate's machine, not in the default pipeline. It is a *reference*,
not an equal-data comparison: BLIP is pretrained on ~129M web image-text pairs
and has never seen CUB's attribute-style sentences ("this bird has ..."), so
low n-gram scores partly measure style mismatch.
"""

from __future__ import annotations


def blip_captions(images: dict, model_id="Salesforce/blip-image-captioning-base",
                  device="cpu", max_new_tokens=30, batch_size=16) -> dict[str, str]:
    """``images``: {image_id: PIL.Image}. Returns {image_id: caption}."""
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id).to(device).eval()
    out, ids = {}, list(images)
    with torch.inference_mode():
        for s in range(0, len(ids), batch_size):
            group = ids[s:s + batch_size]
            inputs = processor(images=[images[i].convert("RGB") for i in group],
                               return_tensors="pt").to(device)
            tokens = model.generate(**inputs, max_new_tokens=max_new_tokens)
            for i, t in zip(group, processor.batch_decode(tokens, skip_special_tokens=True)):
                out[i] = t
    return out
