"""CPU-side QR-SVD / CAT / TIES composition for modular Gemma 4 E4B-it L16-L26 LoRA adapters."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MIDDLE_LAYERS = set(range(16, 27))  # L16..L26 (11/42 layers centered on exact L21 Jungian seat)


def parse_mix_spec(spec: str, normalize: bool = True) -> dict[str, float]:
    weights: dict[str, float] = {}
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected name=weight, got {item!r}")
        name, val_str = item.split("=", 1)
        val = float(val_str.strip().rstrip("%"))
        if val < 0:
            raise ValueError(f"Negative weight not allowed: {item}")
        if val == 0:
            continue
        weights[name.strip()] = weights.get(name.strip(), 0.0) + val
    if not weights:
        raise ValueError("Mix spec produced no positive weights")
    total = sum(weights.values())
    if normalize or total > 1.5:
        weights = {k: v / total for k, v in weights.items()}
    return weights


def verify_middle_band_keys(keys: list[str]) -> dict:
    """Verify every LoRA tensor lies strictly inside L16-L26 text layers with zero vision/audio leakage."""
    seen_layers: set[int] = set()
    lora_count = 0
    for key in keys:
        if "vision_tower" in key or "audio_tower" in key or "embed_vision" in key or "embed_audio" in key:
            raise ValueError(f"Disallowed multimodal tower key in adapter: {key}")
        if ".lora_" not in key:
            continue
        lora_count += 1
        m = re.search(r"language_model\.layers\.(\d+)\.", key)
        if not m or int(m.group(1)) not in MIDDLE_LAYERS:
            raise ValueError(f"LoRA key outside L16-L26 middle band: {key}")
        seen_layers.add(int(m.group(1)))
    if not seen_layers:
        raise ValueError("Adapter contains zero LoRA tensors")
    return {"layers": sorted(seen_layers), "n_layers": len(seen_layers), "n_lora_tensors": lora_count}


def _extract_pairs(state: dict):
    pairs = {}
    for k, v in state.items():
        if k.endswith(".lora_A.weight"):
            pairs.setdefault(k[: -len(".lora_A.weight")], {})["A"] = v
        elif k.endswith(".lora_B.weight"):
            pairs.setdefault(k[: -len(".lora_B.weight")], {})["B"] = v
    return {p: (ab["A"], ab["B"]) for p, ab in pairs.items()}


def compose_pair_cat(components):
    import torch

    a_list, b_list = [], []
    for weight, scale, a, b in components:
        a_list.append(a.to(torch.float32))
        b_list.append(b.to(torch.float32) * (weight * scale))
    a_cat = torch.cat(a_list, dim=0)
    b_cat = torch.cat(b_list, dim=1)
    r_out = int(a_cat.shape[0])
    return a_cat, b_cat, r_out, float(r_out)


def compose_pair_svd(components, target_rank: int, target_alpha: float | None = None):
    """Exact skinny-QR + tiny (R x R) SVD projection back to fixed rank r."""
    import torch

    a_cat, b_cat, r_sum, _ = compose_pair_cat(components)
    r_keep = min(target_rank, r_sum)
    alpha_out = float(target_alpha if target_alpha is not None else r_keep * 2)
    scale_out = alpha_out / float(r_keep)

    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
    u, s, vh = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
    u, s, vh = u[:, :r_keep], s[:r_keep], vh[:r_keep, :]
    sqrt_s = torch.sqrt(torch.clamp(s, min=0.0))
    b_out = (q_b @ (u * sqrt_s.unsqueeze(0))) / scale_out
    a_out = (sqrt_s.unsqueeze(1) * vh) @ q_a.T
    return a_out, b_out, r_keep, alpha_out


def compose_adapters(
    adapter_paths: dict[str, Path],
    weights: dict[str, float],
    out_dir: Path,
    method: str = "svd",
    target_rank: int | None = None,
) -> dict:
    """Compose modular L16-L26 LoRA adapters on CPU and write a standalone PEFT directory."""
    import torch
    from safetensors.torch import load_file, save_file

    loaded = []
    base_cfg = None
    dtype = None
    for name, w in weights.items():
        p = adapter_paths[name]
        cfg = json.loads((p / "adapter_config.json").read_text(encoding="utf-8"))
        st = load_file(str(p / "adapter_model.safetensors"), device="cpu")
        verify_middle_band_keys(list(st.keys()))
        pairs = _extract_pairs(st)
        if base_cfg is None:
            base_cfg = dict(cfg)
            dtype = next(iter(st.values())).dtype
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        loaded.append((name, w, scale, int(cfg["r"]), pairs))

    prefixes = sorted(loaded[0][4].keys())
    for name, _, _, _, pairs in loaded[1:]:
        if sorted(pairs.keys()) != prefixes:
            raise ValueError(f"Mismatched LoRA module keys in {name}")

    rank_keep = target_rank or loaded[0][3]
    out_state = {}
    out_r = rank_keep
    out_alpha = float(rank_keep * 2)

    for pref in prefixes:
        comps = [(w, scale, pairs[pref][0], pairs[pref][1]) for _, w, scale, _, pairs in loaded]
        if method == "cat":
            a_out, b_out, out_r, out_alpha = compose_pair_cat(comps)
        elif method == "svd":
            a_out, b_out, out_r, out_alpha = compose_pair_svd(comps, target_rank=rank_keep)
        else:
            raise ValueError(f"Unknown method: {method}")
        out_state[f"{pref}.lora_A.weight"] = a_out.to(dtype=dtype).contiguous()
        out_state[f"{pref}.lora_B.weight"] = b_out.to(dtype=dtype).contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_state, str(out_dir / "adapter_model.safetensors"))
    new_cfg = dict(base_cfg)
    new_cfg["r"] = int(out_r)
    new_cfg["lora_alpha"] = int(round(out_alpha)) if abs(out_alpha - round(out_alpha)) < 1e-6 else out_alpha
    (out_dir / "adapter_config.json").write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")
    meta = {"method": method, "weights": weights, "r": new_cfg["r"], "lora_alpha": new_cfg["lora_alpha"], "tensors": len(out_state)}
    (out_dir / "composition_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser(description="Compose modular L16-L26 Gemma 4 E4B-it LoRA adapters on CPU")
    ap.add_argument("--adapters-dir", type=Path, required=True)
    ap.add_argument("--mix", required=True, help="e.g. native_discipline=0.70,guardian_coder=0.30")
    ap.add_argument("--method", choices=("svd", "cat"), default="svd")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    weights = parse_mix_spec(args.mix)
    paths = {name: args.adapters_dir / name / "final" for name in weights}
    meta = compose_adapters(paths, weights, args.out, method=args.method)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
