"""Compose arbitrary percentage voice blends from modular L18-L33 Halo LoRA adapters on CPU.

Example:
  python compose_voices.py \
    --adapters-dir /outputs/glimmer-archetypes/modular-v2 \
    --mix heyoka=0.85,healer=0.15 \
    --method svd \
    --out /tmp/voice-heyoka85-healer15

Supports three mathematically sound LoRA composition operators (zero naive A/B cross-term noise):
  - `cat`  : Exact lossless rank concatenation (r_out = sum r_i, ||DeltaW_out - sum w_i DeltaW_i|| = 0).
  - `svd`  : Exact skinny-QR + small (k*r x k*r) SVD projection back to fixed rank r (keeps 113 MB size).
  - `ties` : TIES-Merging (trim low-magnitude entries, elect weighted dominant sign, disjoint average,
             then truncated SVD back to rank r) to prevent sign cancellation between opposing voices.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

MIDDLE_LAYERS = set(range(18, 34))


def parse_mix_spec(spec: str, normalize: bool = True) -> dict[str, float]:
    """Parse `heyoka=0.85,healer=0.15` or `heyoka=85,healer=15` into `{voice: weight}`."""
    weights: dict[str, float] = {}
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected voice=weight in --mix, got {item!r}")
        name, val_str = item.split("=", 1)
        name = name.strip().lower()
        val = float(val_str.strip().rstrip("%"))
        if val < 0:
            raise ValueError(f"Negative weight not allowed for {name}: {val}")
        if val == 0:
            continue
        weights[name] = weights.get(name, 0.0) + val
    if not weights:
        raise ValueError("Mix spec produced no positive weights")
    total = sum(weights.values())
    if normalize or total > 1.5:
        weights = {k: v / total for k, v in weights.items()}
    return weights


def _verify_middle_band_keys(keys: list[str], enforce_middle: bool = True) -> None:
    for key in keys:
        if "vision_tower" in key or "projector" in key or "self_attn.gate_proj" in key:
            raise ValueError(f"Disallowed module key in adapter: {key}")
        if ".lora_" not in key:
            continue
        if enforce_middle:
            m = re.search(r"language_model\.layers\.(\d+)\.", key)
            if not m or int(m.group(1)) not in MIDDLE_LAYERS:
                raise ValueError(f"Adapter key outside L18-L33 middle band: {key}")


def _extract_lora_pairs(state: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Group `(lora_A, lora_B)` tensor pairs keyed by module prefix."""
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in state.items():
        if k.endswith(".lora_A.weight"):
            pairs.setdefault(k[: -len(".lora_A.weight")], {})["A"] = v
        elif k.endswith(".lora_B.weight"):
            pairs.setdefault(k[: -len(".lora_B.weight")], {})["B"] = v
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for prefix, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"Incomplete LoRA pair for {prefix}")
        out[prefix] = (ab["A"], ab["B"])
    return out


def compose_pair_cat(
    components: list[tuple[float, float, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """Exact lossless rank concatenation.

    Each component is `(weight, scale=alpha/r, A [r, d_in], B [d_out, r])`.
    Returns `(A_out [r_sum, d_in], B_out [d_out, r_sum], r_sum, alpha_out=r_sum)` such that
    `(alpha_out / r_sum) * (B_out @ A_out) == sum_i weight_i * scale_i * (B_i @ A_i)`.
    """
    a_list = []
    b_list = []
    import torch

    for weight, scale, a, b in components:
        a_f = a.to(torch.float32)
        b_f = b.to(torch.float32) * (weight * scale)
        a_list.append(a_f)
        b_list.append(b_f)
    a_cat = torch.cat(a_list, dim=0)
    b_cat = torch.cat(b_list, dim=1)
    r_out = int(a_cat.shape[0])
    return a_cat, b_cat, r_out, float(r_out)


def compose_pair_svd(
    components: list[tuple[float, float, torch.Tensor, torch.Tensor]],
    target_rank: int,
    target_alpha: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """Exact low-rank QR-SVD fusion without materializing the full (d_out x d_in) matrix.

    Since DeltaW = B_cat @ A_cat where B_cat is [d_out, R] and A_cat is [R, d_in] (R = sum r_i << d):
      B_cat = Q_B @ R_B   (Q_B: [d_out, R], R_B: [R, R])
      A_cat^T = Q_A @ R_A (Q_A: [d_in, R],  R_A: [R, R])
      DeltaW = Q_B @ (R_B @ R_A^T) @ Q_A^T
    SVD on the tiny (R x R) core matrix M = R_B @ R_A^T gives the exact optimal rank-r approximation!
    """
    import torch

    a_cat, b_cat, r_sum, _ = compose_pair_cat(components)
    r_keep = min(target_rank, r_sum)
    alpha_out = float(target_alpha if target_alpha is not None else r_keep * 2)
    scale_out = alpha_out / float(r_keep)

    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
    core = r_b @ r_a.T
    u, s, vh = torch.linalg.svd(core, full_matrices=False)
    u = u[:, :r_keep]
    s = s[:r_keep]
    vh = vh[:r_keep, :]

    sqrt_s = torch.sqrt(torch.clamp(s, min=0.0))
    b_out = (q_b @ (u * sqrt_s.unsqueeze(0))) / scale_out
    a_out = (sqrt_s.unsqueeze(1) * vh) @ q_a.T
    return a_out, b_out, r_keep, alpha_out


def compose_pair_ties(
    components: list[tuple[float, float, torch.Tensor, torch.Tensor]],
    target_rank: int,
    density: float = 0.5,
    target_alpha: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """TIES-Merging on exact effective deltas (trim -> weighted sign election -> disjoint merge -> SVD)."""
    import torch

    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    deltas = []
    weights = []
    for weight, scale, a, b in components:
        delta = (b.to(torch.float32) @ a.to(torch.float32)) * scale
        if density < 1.0:
            flat = delta.abs().reshape(-1)
            k = max(1, int(round(flat.numel() * density)))
            thresh = torch.topk(flat, k, sorted=False).values.min()
            delta = torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))
        deltas.append(delta)
        weights.append(weight)

    weighted_sum = sum(w * d for w, d in zip(weights, deltas))
    elected_sign = torch.sign(weighted_sum)
    merged = torch.zeros_like(deltas[0])
    weight_denom = torch.zeros_like(deltas[0])
    for w, d in zip(weights, deltas):
        agree = (torch.sign(d) == elected_sign) & (d != 0)
        merged = merged + torch.where(agree, w * d, torch.zeros_like(d))
        weight_denom = weight_denom + torch.where(agree, torch.full_like(d, w), torch.zeros_like(d))
    merged = torch.where(weight_denom > 0, merged / weight_denom, torch.zeros_like(merged))

    r_keep = min(target_rank, min(merged.shape))
    alpha_out = float(target_alpha if target_alpha is not None else r_keep * 2)
    scale_out = alpha_out / float(r_keep)

    u, s, vh = torch.linalg.svd(merged, full_matrices=False)
    u = u[:, :r_keep]
    s = s[:r_keep]
    vh = vh[:r_keep, :]
    sqrt_s = torch.sqrt(torch.clamp(s, min=0.0))
    b_out = (u * sqrt_s.unsqueeze(0)) / scale_out
    a_out = sqrt_s.unsqueeze(1) * vh
    return a_out, b_out, r_keep, alpha_out


def compose_adapters(
    adapter_paths: dict[str, Path],
    weights: dict[str, float],
    out_dir: Path,
    method: str = "svd",
    target_rank: int | None = None,
    ties_density: float = 0.5,
    dtype: "torch.dtype | None" = None,
    enforce_middle: bool = True,
) -> dict:
    """Compose multiple compatible PEFT LoRA adapters into a single deployable PEFT adapter."""
    import torch
    from safetensors.torch import load_file, save_file

    if dtype is None:
        dtype = torch.bfloat16
    if method not in ("cat", "svd", "ties"):
        raise ValueError(f"Unsupported composition method {method!r}; choose from cat, svd, ties")

    loaded_states: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    loaded_cfgs: dict[str, dict] = {}
    module_prefixes: set[str] | None = None

    for voice, w in weights.items():
        if voice not in adapter_paths:
            raise ValueError(f"Voice {voice!r} requested in mix but missing from adapter_paths ({sorted(adapter_paths)})")
        ad_dir = Path(adapter_paths[voice])
        cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
        state = load_file(str(ad_dir / "adapter_model.safetensors"), device="cpu")
        _verify_middle_band_keys(list(state.keys()), enforce_middle=enforce_middle)
        pairs = _extract_lora_pairs(state)
        if module_prefixes is None:
            module_prefixes = set(pairs.keys())
        elif set(pairs.keys()) != module_prefixes:
            raise ValueError(f"Adapter {voice!r} target modules differ from first adapter")
        loaded_states[voice] = pairs
        loaded_cfgs[voice] = cfg

    assert module_prefixes is not None
    first_cfg = next(iter(loaded_cfgs.values()))
    base_rank = int(target_rank or first_cfg["r"])
    out_tensors: dict[str, torch.Tensor] = {}
    out_rank = base_rank
    out_alpha = float(base_rank * 2)

    for prefix in sorted(module_prefixes):
        components = []
        for voice, w in weights.items():
            cfg = loaded_cfgs[voice]
            scale = float(cfg["lora_alpha"]) / float(cfg["r"])
            a, b = loaded_states[voice][prefix]
            components.append((w, scale, a, b))
        if method == "cat":
            a_out, b_out, out_rank, out_alpha = compose_pair_cat(components)
        elif method == "svd":
            a_out, b_out, out_rank, out_alpha = compose_pair_svd(components, target_rank=base_rank)
        else:
            a_out, b_out, out_rank, out_alpha = compose_pair_ties(
                components, target_rank=base_rank, density=ties_density
            )
        out_tensors[f"{prefix}.lora_A.weight"] = a_out.to(dtype).contiguous()
        out_tensors[f"{prefix}.lora_B.weight"] = b_out.to(dtype).contiguous()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(out_dir / "adapter_model.safetensors"))

    out_cfg = dict(first_cfg)
    out_cfg["r"] = int(out_rank)
    out_cfg["lora_alpha"] = int(round(out_alpha)) if abs(out_alpha - round(out_alpha)) < 1e-6 else out_alpha
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "method": method,
        "weights": {k: round(v, 6) for k, v in weights.items()},
        "rank": out_cfg["r"],
        "lora_alpha": out_cfg["lora_alpha"],
        "tensor_count": len(out_tensors),
        "sources": {v: str(adapter_paths[v]) for v in weights},
    }
    (out_dir / "composition_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def discover_adapters(adapters_dir: Path) -> dict[str, Path]:
    """Find per-voice adapter directories under `<adapters_dir>/<voice>/final` or `<voice>`."""
    root = Path(adapters_dir)
    found: dict[str, Path] = {}
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        for candidate in (child / "final", child / "smpo" / "final", child / "sdpg" / "final", child):
            if (candidate / "adapter_config.json").exists() and (candidate / "adapter_model.safetensors").exists():
                found[child.name.lower()] = candidate
                break
    return found


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapters-dir", type=Path, required=True, help="Directory holding per-voice L18-L33 adapters")
    p.add_argument("--mix", type=str, required=True, help="Voice blend, e.g. 'heyoka=0.85,healer=0.15'")
    p.add_argument("--method", choices=("cat", "svd", "ties"), default="svd")
    p.add_argument("--rank", type=int, default=None, help="Target rank for svd/ties (defaults to source adapter rank)")
    p.add_argument("--ties-density", type=float, default=0.5)
    p.add_argument("--no-normalize", action="store_true", help="Do not auto-normalize weights summing <= 1.5")
    p.add_argument("--out", type=Path, required=True)
    return p


def main() -> None:
    args = build_parser().parse_args()
    weights = parse_mix_spec(args.mix, normalize=not args.no_normalize)
    adapters = discover_adapters(args.adapters_dir)
    manifest = compose_adapters(
        adapter_paths=adapters,
        weights=weights,
        out_dir=args.out,
        method=args.method,
        target_rank=args.rank,
        ties_density=args.ties_density,
    )
    print("GLIMMER_VOICE_COMPOSED", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
