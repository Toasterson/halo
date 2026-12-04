"""Verify the glyph tokenizer and both trainable vocabulary matrices in an export."""

import argparse
import json
import math
from pathlib import Path

from safetensors import safe_open
from transformers import AutoTokenizer
from website import SIGNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    root = args.checkpoint
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    glyphs = "".join(SIGNS.values())
    ids = tokenizer.encode(glyphs, add_special_tokens=False)
    if len(ids) != len(SIGNS) or len(set(ids)) != len(ids) or tokenizer.decode(ids) != glyphs:
        raise ValueError("Glyph text does not round-trip as one ID per sign")
    for glyph, token in zip(glyphs, ids, strict=True):
        if tokenizer.encode(glyph, add_special_tokens=False) != [token]:
            raise ValueError(f"Glyph {glyph} changes ID between isolated and adjacent use")
    weights = root / "adapter_model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as adapter:
        keys = list(adapter.keys())
        if not any(".lora_" in key for key in keys):
            raise ValueError("Checkpoint contains no attention LoRA weights")
        for module in ("embed_tokens", "lm_head"):
            found = [key for key in keys if key.endswith(f".{module}.weight")]
            if len(found) != 1 or adapter.get_slice(found[0]).get_shape()[0] <= max(ids):
                raise ValueError(f"Checkpoint is missing glyph rows for {module}")
    state = json.loads((root / "trainer_state.json").read_text())
    losses = [row["loss"] for row in state["log_history"] if "loss" in row]
    if not losses or not all(math.isfinite(loss) for loss in losses):
        raise ValueError("Training loss was missing or nonfinite")
    print("HIGH_GRUG_GLYPH_CHECKPOINT_OK", dict(zip(SIGNS, ids, strict=True)), losses, weights.stat().st_size)  # noqa: T201


if __name__ == "__main__":
    main()
