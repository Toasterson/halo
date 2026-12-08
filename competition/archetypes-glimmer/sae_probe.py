"""Frozen Layer-24 TopK SAE probing and steering for Muse Glimmer 30B archetypes.

Builds on Robin Kroonen's Apache-2.0 Glimmer Scope SAE & steering formulation:
  - Code reference: https://github.com/kroonen-ai/glimmer-scope
  - Pretrained SAEs: https://huggingface.co/kroonen-ai/glimmer-scope-saes (rev a3fd6c9)

No external judge API key is required; all SAE encoding, feature ranking, direction blending,
and steering run locally inside the Halo 1.3.0 image with torch + safetensors + huggingface_hub.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from archetypes import ARCHETYPES, MODEL, REVISION, build_contrastive_pairs

SAE_REPO = "kroonen-ai/glimmer-scope-saes"
SAE_REVISION = "a3fd6c963f5f86a1510874276fddd1e649440681"
DEFAULT_LAYER = 24
ANSWER_CHANNEL = " to=user<|message|>"


def format_answer_prompt(rendered: str) -> str:
    """Append Muse Glimmer's user-recipient channel opener without duplicating <|start|>assistant."""
    if rendered.endswith("<|start|>assistant"):
        return rendered + ANSWER_CHANNEL
    return rendered + "<|start|>assistant" + ANSWER_CHANNEL


@dataclass
class SAEConfig:
    layer: int
    n_latents: int
    k: int
    d_in: int
    input_scale: float
    k_aux: int = 512
    aux_coef: float = 0.03125
    dead_after_tokens: int = 10_000_000


class StopForward(Exception):
    pass


def load_topk_sae(repo_id: str = SAE_REPO, layer: int = DEFAULT_LAYER, revision: str = SAE_REVISION, device: str = "cuda"):
    """Download and load one frozen TopK SAE from kroonen-ai/glimmer-scope-saes."""
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    cfg_path = Path(hf_hub_download(repo_id=repo_id, filename=f"layer-{layer}/cfg.json", revision=revision))
    weights_path = Path(hf_hub_download(repo_id=repo_id, filename=f"layer-{layer}/sae.safetensors", revision=revision))
    cfg = SAEConfig(**json.loads(cfg_path.read_text(encoding="utf-8")))
    state = load_file(str(weights_path), device="cpu")

    class FrozenTopKSAE:
        def __init__(self, config: SAEConfig, tensors: dict):
            self.cfg = config
            self.b_dec = tensors["b_dec"].float().to(device)
            self.b_enc = tensors["b_enc"].float().to(device)
            self.W_enc = tensors["W_enc"].float().to(device)
            self.W_dec = tensors["W_dec"].float().to(device)

        @torch.inference_mode()
        def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pre = (x - self.b_dec) @ self.W_enc + self.b_enc
            vals, idx = pre.topk(self.cfg.k, dim=-1)
            return F.relu(vals), idx

        def steering_vector(self, latent: int, activation: float) -> torch.Tensor:
            return self.W_dec[latent] * (activation / self.cfg.input_scale)

        def blend_direction(self, ranked: list[dict]) -> torch.Tensor:
            weights = torch.tensor([r["mean_diff"] for r in ranked], device=self.W_dec.device, dtype=torch.float32)
            rows = self.W_dec[[r["latent"] for r in ranked]]
            direction = (weights[:, None] * rows).sum(0)
            return direction / direction.norm().clamp_min(1e-8)

    return FrozenTopKSAE(cfg, state)


def decoder_layers(model):
    """Locate MuseGlimmerTextDecoderLayer list across stock and PEFT-wrapped models."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.language_model.layers


def language_model(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.language_model


def residual_at_layer(model, input_ids, attention_mask, layer: int):
    import torch

    captured = {}

    def hook(_module, _inputs, output):
        captured["acts"] = output[0] if isinstance(output, tuple) else output
        raise StopForward

    handle = decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            language_model(model)(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except StopForward:
        pass
    finally:
        handle.remove()
    return captured["acts"]


@contextmanager
def residual_steering(model, layer: int, vector):
    """Add `vector` to the residual stream after `layer` at every token position."""

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (output[0] + vector.to(output[0].dtype),) + output[1:]
        return output + vector.to(output.dtype)

    handle = decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def answer_prefix(tokenizer, user_prompt: str, system_prompt: str | None = None) -> str:
    messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
        {"role": "user", "content": user_prompt}
    ]
    rendered = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, reasoning_strength="low"
    )
    return format_answer_prompt(rendered)


def answer_sae_activations(model, tokenizer, sae, prompt: str, answer: str):
    """Mean L24 SAE latent activations and mean raw residual over answer tokens."""
    import torch

    prefix = answer_prefix(tokenizer, prompt)
    n_prefix = len(tokenizer(prefix, add_special_tokens=False).input_ids)
    enc = tokenizer(prefix + answer, return_tensors="pt", add_special_tokens=False)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    acts = residual_at_layer(model, enc["input_ids"], enc["attention_mask"], sae.cfg.layer)[0, n_prefix:].float()
    if acts.shape[0] == 0:
        raise ValueError("Empty answer token slice when probing SAE activations")
    vals, idx = sae.encode(acts * sae.cfg.input_scale)
    dense = torch.zeros(sae.cfg.n_latents, device=acts.device, dtype=torch.float32)
    dense.index_add_(0, idx.reshape(-1), vals.reshape(-1))
    return dense / acts.shape[0], acts.mean(0)


def rank_sae_features(arch_acts, neut_acts, top_k: int = 32) -> list[dict]:
    """Rank SAE latents by mean_diff * directional consistency across paired responses."""
    diff = arch_acts - neut_acts
    mean_diff = diff.mean(0)
    consistency = (diff > 0).float().mean(0)
    score = mean_diff * consistency
    values, latents = score.topk(top_k)
    return [
        {
            "latent": int(lat),
            "score": round(float(val), 4),
            "mean_diff": round(float(mean_diff[lat]), 4),
            "consistency": round(float(consistency[lat]), 3),
            "archetype_mean": round(float(arch_acts[:, lat].mean()), 4),
            "neutral_mean": round(float(neut_acts[:, lat].mean()), 4),
        }
        for val, lat in zip(values, latents)
        if float(val) > 0.0
    ]


def score_answer_against_directions(answer_sae_vec, answer_resid, direction_specs: dict) -> dict:
    """Project one generated answer's L24 SAE/residual state onto every Jungian archetype axis."""
    latent_counts: dict[int, int] = {}
    for spec in direction_specs.values():
        for row in spec["top_latents"]:
            latent_counts[row["latent"]] = latent_counts.get(row["latent"], 0) + 1

    scores = {}
    for arch, spec in direction_specs.items():
        latents = [row["latent"] for row in spec["top_latents"]]
        weights = [row["mean_diff"] for row in spec["top_latents"]]
        if not latents:
            scores[arch] = {"sae_weighted": 0.0, "unique_weighted": 0.0, "caa_cos": 0.0}
            continue
        w_sum = sum(abs(w) for w in weights) or 1.0
        sae_val = sum(float(answer_sae_vec[lat]) * w for lat, w in zip(latents, weights)) / w_sum
        uniq_pairs = [(lat, w) for lat, w in zip(latents, weights) if latent_counts.get(lat, 0) == 1]
        if uniq_pairs:
            u_sum = sum(abs(w) for _, w in uniq_pairs) or 1.0
            uniq_val = sum(float(answer_sae_vec[lat]) * w for lat, w in uniq_pairs) / u_sum
        else:
            uniq_val = sae_val
        scores[arch] = {"sae_weighted": round(sae_val, 5), "unique_weighted": round(uniq_val, 5)}
        if "caa_unit" in spec and answer_resid is not None:
            import torch

            vec = torch.tensor(spec["caa_unit"], device=answer_resid.device, dtype=torch.float32)
            denom = answer_resid.norm().clamp_min(1e-8)
            scores[arch]["caa_cos"] = round(float((answer_resid @ vec) / denom), 5)
    return scores


def extract_archetype_directions(
    model, tokenizer, sae, top_k: int = 32, split_seed: int = 42, save_caa: bool = True
) -> dict:
    """Discover Layer-24 SAE latent profiles and CAA directions for all 4 Akh-Medu archetypes."""
    import random
    import torch

    pairs_by_arch = build_contrastive_pairs()
    out = {
        "model": MODEL,
        "revision": REVISION,
        "sae_repo": SAE_REPO,
        "sae_revision": SAE_REVISION,
        "layer": sae.cfg.layer,
        "input_scale": sae.cfg.input_scale,
        "archetypes": {},
    }
    for arch in ARCHETYPES:
        pairs = pairs_by_arch[arch][:]
        random.Random(split_seed).shuffle(pairs)
        split = max(1, (len(pairs) * 2) // 3)
        fit_pairs, val_pairs = pairs[:split], pairs[split:]

        fit_a_sae, fit_n_sae, fit_a_res, fit_n_res = [], [], [], []
        for row in fit_pairs:
            a_sae, a_res = answer_sae_activations(model, tokenizer, sae, row["prompt"], row["archetype"])
            n_sae, n_res = answer_sae_activations(model, tokenizer, sae, row["prompt"], row["neutral"])
            fit_a_sae.append(a_sae)
            fit_n_sae.append(n_sae)
            fit_a_res.append(a_res)
            fit_n_res.append(n_res)

        ranked = rank_sae_features(torch.stack(fit_a_sae), torch.stack(fit_n_sae), top_k=top_k)
        sae_dir = sae.blend_direction(ranked)
        caa_raw = (torch.stack(fit_a_res) - torch.stack(fit_n_res)).mean(0)
        caa_unit = caa_raw / caa_raw.norm().clamp_min(1e-8)
        median_resid_norm = float(torch.stack(fit_n_res).norm(dim=-1).median())

        # Held-out linear detector accuracy on the 1/3 validation split
        sae_hits = 0
        caa_hits = 0
        for row in val_pairs:
            a_sae, a_res = answer_sae_activations(model, tokenizer, sae, row["prompt"], row["archetype"])
            n_sae, n_res = answer_sae_activations(model, tokenizer, sae, row["prompt"], row["neutral"])
            if float((a_res @ sae_dir)) > float((n_res @ sae_dir)):
                sae_hits += 1
            if float((a_res @ caa_unit)) > float((n_res @ caa_unit)):
                caa_hits += 1

        entry = {
            "fit_pairs": len(fit_pairs),
            "val_pairs": len(val_pairs),
            "val_sae_detector_acc": round(sae_hits / max(1, len(val_pairs)), 3),
            "val_caa_detector_acc": round(caa_hits / max(1, len(val_pairs)), 3),
            "median_resid_norm": round(median_resid_norm, 5),
            "top_latents": ranked,
        }
        if save_caa:
            entry["caa_unit"] = [round(float(x), 6) for x in caa_unit.cpu().tolist()]
        out["archetypes"][arch] = entry
        print(
            "GLIMMER_ARCHETYPE_SAE_FIT",
            arch,
            f"val_sae_acc={entry['val_sae_detector_acc']}",
            f"val_caa_acc={entry['val_caa_detector_acc']}",
            f"top_latent={ranked[0]['latent'] if ranked else None}",
            flush=True,
        )
    return out


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON for L24 SAE archetype directions")
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    sae = load_topk_sae(layer=args.layer, device="cuda")
    result = extract_archetype_directions(model, tokenizer, sae, top_k=args.top_k, split_seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
