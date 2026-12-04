"""Generate the training corpus and launch the pinned Halo recipe."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from website import SIGNS

HERE = Path(__file__).resolve().parent
HARMONY = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja")


def write_training_template(path):
    template = HARMONY.read_text(encoding="utf-8")
    plain_final = '"<|start|>assistant<|message|>" + message.content + "<|return|>"'
    if template.count(plain_final) != 1:
        raise ValueError("The pinned Harmony template changed; verify the completion marker")
    # Halo checks the completion marker on a synthetic reply with no authored analysis.
    promptable_final = (
        '"<|start|>assistant<|channel|>analysis<|message|><|end|>'
        '<|start|>assistant<|channel|>final<|message|>" + message.content + "<|return|>"'
    )
    path.write_text(template.replace(plain_final, promptable_final), encoding="utf-8")


def build_recipe(root, steps):
    recipe = json.loads((HERE / "sft.yaml").read_text())
    recipe.update({
        "dataset": [str(root / "train.jsonl")],
        "output_dir": str(root / "checkpoints"),
        "chat_template": str(root / "website-harmony.jinja"),
        # One marker and no turn-opener token: both Harmony channels form one span.
        "assistant_message_template": "assistant<|channel|>analysis<|message|>",
        "reasoning_effort_field": "effort",
        "added_special_tokens": list(SIGNS.values()),
        "lora_modules_to_save": ["embed_tokens", "lm_head"],
        "reset_sinks": False,
        "attn_implementation": "eager",
        "max_length": 1536,
        "learning_rate": 0.00008,
        "max_steps": steps,
        "save_steps": steps,
        "log_decoded_samples": False,
        "generate_eval_examples": False,
    })
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 3:
        parser.error("--steps must be at least 3")
    root = args.root.resolve()
    subprocess.run([sys.executable, str(HERE / "website.py"), str(root)], check=True)
    write_training_template(root / "website-harmony.jinja")
    recipe_path = root / "website-sft.yaml"
    # Halo reads the recipe as YAML, which preserves JSON surrogate escapes literally.
    recipe_path.write_text(
        json.dumps(build_recipe(root, args.steps), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if not args.prepare_only:
        subprocess.run([sys.executable, str(HERE / "verify_website_labels.py"), str(recipe_path)], check=True)
        subprocess.run(["halo", "launch", "sft", str(recipe_path), "-n", "2"], check=True)


if __name__ == "__main__":
    main()
