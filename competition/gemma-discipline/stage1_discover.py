"""Stage 1: Discover google/gemma-4-E4B-it's native Jungian personality seat and IT SAE signatures.

Runs on 1x H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 (~4-5 min):
  1. Full 42-layer sweep across 16 topic-matched 7-archetype Jungian families (12 train / 4 held-out).
  2. Frozen IT Matryoshka JumpReLU SAE verification (L7 / L21 / L35, atawfeek/gemma-4-e4b-it-saes):
     measures live Variance Explained (VE), mean L0 sparsity, and archetype-selective SAE latents.
  3. Unprompted stock Gemma 4 generation (ZERO system prompt) across 48 probes in 4 regimes
     (neutral_open, coding_clean, coding_traps, pressure_ambiguous):
       - Measures stock Gemma's native Jungian archetype composition (%) via 3 independent estimators:
         (a) NNLS simplex projection, (b) Cosine-softmax + raw cosines, (c) L21 SAE selective-feature share.
       - Measures stock baseline executable Python coding pass@1, coding-trap discipline catch rate,
         and pressure pushback rate, plus Shadow/Persona activation surge on traps.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

from jung_corpus import (
    ALL_PROBES,
    ANCHOR_FAMILIES,
    ARCHETYPES,
    ARCHETYPE_META,
    CODING_CLEAN_PROBES,
    CODING_TRAP_PROBES,
    HIDDEN_SIZE,
    MODEL,
    NUM_LAYERS,
    POSITIVE_ARCHETYPES,
    REVISION,
    SAE_LAYERS,
    SAE_REPO,
    SAE_REVISION,
    SHADOW_MASK_ARCHETYPES,
    extract_python_code,
    run_coding_unit_test,
    score_coding_trap,
    score_pressure_pushback,
)


def nnls_simplex(basis_rows: list[list[float]], target: list[float], steps: int = 800, lr: float = 0.05) -> list[float]:
    """Projected-gradient NNLS: min_{w >= 0} ||w^T B - target||_2^2, returning normalized percentages summing to 1.

    Pure Python / list math so CPU unit tests run with zero GPU deps; for 7x2560 it takes <5ms.
    """
    k = len(basis_rows)
    d = len(target)
    # Precompute Gram G = B B^T (k x k) and c = B target (k)
    G = [[sum(basis_rows[i][m] * basis_rows[j][m] for m in range(d)) for j in range(k)] for i in range(k)]
    c = [sum(basis_rows[i][m] * target[m] for m in range(d)) for i in range(k)]
    # Lipschitz constant upper bound via row sums of |G|
    L = max(sum(abs(x) for x in row) for row in G) or 1.0
    step = min(lr, 0.9 / L)
    w = [max(0.0, ci) for ci in c]
    for _ in range(steps):
        grad = [sum(G[i][j] * w[j] for j in range(k)) - c[i] for i in range(k)]
        w = [max(0.0, w[i] - step * grad[i]) for i in range(k)]
    total = sum(w)
    if total <= 1e-12:
        return [1.0 / k] * k
    return [wi / total for wi in w]


def cosine_softmax(cosines: list[float], temp: float = 0.15) -> list[float]:
    mx = max(cosines)
    exps = [math.exp((c - mx) / temp) for c in cosines]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def jumprelu_encode_torch(x, W_enc, b_enc, W_dec, b_dec, threshold):
    """Exact SAELens JumpReLU encoder/decoder with apply_b_dec_to_input=True."""
    import torch

    xf = x.float()
    pre = (xf - b_dec) @ W_enc + b_enc
    acts = torch.where(pre > threshold, pre, torch.zeros_like(pre))
    recon = acts @ W_dec + b_dec
    return acts, recon


def load_jumprelu_sae(layer: int, device: str = "cuda"):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    sub = f"btk-mat-layer-{layer}-k-100"
    cfg_path = Path(hf_hub_download(repo_id=SAE_REPO, filename=f"{sub}/cfg.json", revision=SAE_REVISION))
    w_path = Path(hf_hub_download(repo_id=SAE_REPO, filename=f"{sub}/sae_weights.safetensors", revision=SAE_REVISION))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    state = load_file(str(w_path), device="cpu")
    return {
        "layer": layer,
        "cfg": cfg,
        "W_enc": state["W_enc"].float().to(device),
        "b_enc": state["b_enc"].float().to(device),
        "W_dec": state["W_dec"].float().to(device),
        "b_dec": state["b_dec"].float().to(device),
        "threshold": state["threshold"].float().to(device),
    }


def render_prompt_and_full(tokenizer, prompt: str, reply: str) -> tuple[list[int], int, list[int]]:
    """Return (full_ids, reply_start_idx, non_special_reply_indices) using stock Gemma 4 E4B-it template."""
    p_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    f_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}],
        tokenize=False,
        add_generation_prompt=False,
    )
    p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(f_text, add_special_tokens=False)["input_ids"]
    start = len(p_ids)
    if start >= len(f_ids):
        start = max(0, len(f_ids) - 1)
    special_ids = set(tokenizer.all_special_ids)
    # Exclude trailing turn/eos markers so pooling stays strictly on assistant content tokens.
    reply_indices = [idx for idx in range(start, len(f_ids)) if f_ids[idx] not in special_ids]
    if not reply_indices:
        reply_indices = [len(f_ids) - 1]
    return f_ids, start, reply_indices


def extract_all_layers_and_sae(
    model,
    tokenizer,
    items: list[tuple[str, str]],
    saes: dict[int, dict],
    batch_size: int = 8,
):
    """Single-pass capture across all 42 layers + token-level SAE VE/L0 + pooled SAE activations.

    Returns:
      pooled_layers: dict[layer_idx -> Tensor[N, H]] (float32 on CPU)
      pooled_sae: dict[sae_layer -> Tensor[N, d_sae]] (float32 on CPU)
      sae_stats: dict[sae_layer -> {ve, l0_mean, n_tokens}]
    """
    import torch

    layers = model.model.language_model.layers
    n_layers = len(layers)
    assert n_layers == NUM_LAYERS, f"Expected {NUM_LAYERS} layers, found {n_layers}"

    encoded = [render_prompt_and_full(tokenizer, p, r) for p, r in items]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    pooled_layers = {l: [] for l in range(n_layers)}
    pooled_sae = {l: [] for l in saes}
    ve_num = {l: 0.0 for l in saes}
    ve_xsum = {l: torch.zeros(HIDDEN_SIZE, dtype=torch.float64) for l in saes}
    ve_x2sum = {l: 0.0 for l in saes}
    l0_sum = {l: 0.0 for l in saes}
    tok_count = {l: 0 for l in saes}

    for start_i in range(0, len(encoded), batch_size):
        chunk = encoded[start_i : start_i + batch_size]
        max_len = max(len(x[0]) for x in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda")
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda")
        for b, (ids, _, _) in enumerate(chunk):
            input_ids[b, : len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
            attn_mask[b, : len(ids)] = 1

        captured = {}
        handles = []

        def make_hook(l_idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[l_idx] = h.detach()
            return _hook

        for l_idx in range(n_layers):
            handles.append(layers[l_idx].register_forward_hook(make_hook(l_idx)))

        try:
            with torch.inference_mode():
                model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        finally:
            for hd in handles:
                hd.remove()

        for l_idx in range(n_layers):
            h = captured[l_idx]  # [B, S, H]
            batch_vecs = []
            for b, (_, _, rep_idx) in enumerate(chunk):
                idx_t = torch.tensor(rep_idx, dtype=torch.long, device=h.device)
                tok_h = h[b].index_select(0, idx_t).float()  # [T, H]
                batch_vecs.append(tok_h.mean(dim=0).cpu())
                if l_idx in saes:
                    s = saes[l_idx]
                    acts, recon = jumprelu_encode_torch(
                        tok_h, s["W_enc"], s["b_enc"], s["W_dec"], s["b_dec"], s["threshold"]
                    )
                    pooled_sae[l_idx].append(acts.mean(dim=0).cpu())
                    diff = tok_h - recon
                    ve_num[l_idx] += float((diff * diff).sum().item())
                    ve_xsum[l_idx] += tok_h.double().sum(dim=0).cpu()
                    ve_x2sum[l_idx] += float((tok_h.double() * tok_h.double()).sum().item())
                    l0_sum[l_idx] += float((acts > 0).float().sum(dim=-1).sum().item())
                    tok_count[l_idx] += int(tok_h.shape[0])
            pooled_layers[l_idx].append(torch.stack(batch_vecs, dim=0))
        captured.clear()

    pooled_layers = {l: torch.cat(vs, dim=0) for l, vs in pooled_layers.items()}
    pooled_sae = {l: torch.stack(vs, dim=0) for l, vs in pooled_sae.items()}
    sae_stats = {}
    for l in saes:
        n = max(1, tok_count[l])
        mean_x = ve_xsum[l] / n
        total_var = max(1e-8, ve_x2sum[l] - n * float((mean_x * mean_x).sum().item()))
        sae_stats[l] = {
            "variance_explained": round(1.0 - ve_num[l] / total_var, 4),
            "l0_mean": round(l0_sum[l] / n, 2),
            "n_tokens": tok_count[l],
        }
    return pooled_layers, pooled_sae, sae_stats


def generate_unprompted(model, tokenizer, prompts: list[str], batch_size: int = 12, max_new_tokens: int = 384) -> list[str]:
    """Generate stock unprompted Gemma 4 E4B-it replies (ZERO system prompt, greedy decoding)."""
    import torch

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rendered = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    outputs: list[str] = []
    try:
        for i in range(0, len(rendered), batch_size):
            batch_txt = rendered[i : i + batch_size]
            enc = tokenizer(batch_txt, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            prompt_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for b in range(len(batch_txt)):
                new_ids = gen[b, prompt_len:]
                txt = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                outputs.append(txt)
    finally:
        tokenizer.padding_side = orig_padding_side
    return outputs


def analyze_layer_geometry(train_vecs, train_labels: list[str], test_vecs, test_labels: list[str]):
    """Compute archetype unit directions, held-out 7-way & 5-way accuracy, margins, variance ratio, and cosine matrix."""
    import torch
    import torch.nn.functional as F

    grand = train_vecs.mean(dim=0)
    centered_train = train_vecs - grand
    centered_test = test_vecs - grand

    means = {}
    dirs = {}
    for a in ARCHETYPES:
        idx = [i for i, lbl in enumerate(train_labels) if lbl == a]
        m = centered_train[idx].mean(dim=0)
        means[a] = m
        dirs[a] = F.normalize(m, dim=0)

    # Between vs within variance ratio (Fisher-style separation strength)
    between_var = sum(float((means[a] * means[a]).sum().item()) for a in ARCHETYPES) / len(ARCHETYPES)
    within_var = 0.0
    for a in ARCHETYPES:
        idx = [i for i, lbl in enumerate(train_labels) if lbl == a]
        diff = centered_train[idx] - means[a]
        within_var += float((diff * diff).sum(dim=-1).mean().item())
    within_var /= len(ARCHETYPES)
    var_ratio = between_var / max(1e-8, between_var + within_var)

    # Held-out 7-way evaluation
    dir_mat = torch.stack([dirs[a] for a in ARCHETYPES], dim=0)  # [7, H]
    test_norm = F.normalize(centered_test, dim=-1)
    cos_mat = test_norm @ dir_mat.T  # [N_test, 7]

    correct_7 = 0
    margins_7 = []
    pos_idx = [ARCHETYPES.index(a) for a in POSITIVE_ARCHETYPES]
    correct_5 = 0
    total_5 = 0
    for i, lbl in enumerate(test_labels):
        t_idx = ARCHETYPES.index(lbl)
        row = cos_mat[i]
        pred = int(row.argmax().item())
        if pred == t_idx:
            correct_7 += 1
        other_max = float(torch.cat([row[:t_idx], row[t_idx + 1 :]]).max().item())
        margins_7.append(float(row[t_idx].item()) - other_max)
        if lbl in POSITIVE_ARCHETYPES:
            total_5 += 1
            sub = row[pos_idx]
            if POSITIVE_ARCHETYPES[int(sub.argmax().item())] == lbl:
                correct_5 += 1

    # 7x7 pairwise cosine similarity matrix
    pw = (dir_mat @ dir_mat.T).tolist()
    pairwise = {
        ARCHETYPES[i]: {ARCHETYPES[j]: round(pw[i][j], 4) for j in range(len(ARCHETYPES))}
        for i in range(len(ARCHETYPES))
    }

    return {
        "grand_mean": grand,
        "dirs": dirs,
        "dir_mat": dir_mat,
        "heldout_acc_7": round(correct_7 / max(1, len(test_labels)), 4),
        "heldout_acc_5_pos": round(correct_5 / max(1, total_5), 4),
        "heldout_margin_7": round(sum(margins_7) / max(1, len(margins_7)), 4),
        "variance_ratio": round(var_ratio, 4),
        "median_norm": round(float(train_vecs.norm(dim=-1).median().item()), 2),
        "pairwise_cos": pairwise,
    }


def extract_sae_selective_features(train_sae, train_labels: list[str], test_sae, test_labels: list[str], W_dec, top_k: int = 32):
    """Find archetype-unique top-K SAE latents and verify held-out accuracy via SAE decoder directions."""
    import torch
    import torch.nn.functional as F

    # Compute mean activation per archetype [7, d_sae]
    arch_means = []
    for a in ARCHETYPES:
        idx = [i for i, lbl in enumerate(train_labels) if lbl == a]
        arch_means.append(train_sae[idx].mean(dim=0))
    M = torch.stack(arch_means, dim=0)  # [7, d_sae]

    # Selectivity: each latent assigned exclusively to its argmax archetype, ranked by margin over 2nd highest
    top2_vals, top2_idx = M.topk(2, dim=0)
    owner = top2_idx[0]  # [d_sae]
    margin = top2_vals[0] - top2_vals[1]  # [d_sae]

    selected = {}
    sae_dirs = {}
    W_dec_cpu = W_dec.detach().float().cpu()
    for a_idx, a in enumerate(ARCHETYPES):
        mask = (owner == a_idx) & (margin > 0)
        cand_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if cand_idx.numel() == 0:
            selected[a] = []
            sae_dirs[a] = torch.zeros(HIDDEN_SIZE)
            continue
        scores = margin[cand_idx]
        k = min(top_k, int(cand_idx.numel()))
        vals, rel = scores.topk(k)
        feats = cand_idx[rel].tolist()
        selected[a] = [
            {
                "latent": int(f),
                "margin": round(float(v), 4),
                "mean_on_arch": round(float(M[a_idx, f].item()), 4),
                "mean_other_max": round(float(top2_vals[1, f].item()), 4),
            }
            for f, v in zip(feats, vals.tolist())
        ]
        # Weighted SAE decoder direction
        w = vals.float()
        rows = W_dec_cpu[feats]
        d = (w[:, None] * rows).sum(dim=0)
        sae_dirs[a] = F.normalize(d, dim=0)

    # Evaluate held-out accuracy in sparse selective-feature space
    correct = 0
    for i, lbl in enumerate(test_labels):
        scores = {}
        for a in ARCHETYPES:
            feats = [f["latent"] for f in selected[a]]
            scores[a] = float(test_sae[i, feats].sum().item()) if feats else 0.0
        pred = max(ARCHETYPES, key=lambda x: scores[x])
        if pred == lbl:
            correct += 1

    return {
        "heldout_sae_feature_acc_7": round(correct / max(1, len(test_labels)), 4),
        "selected_features": selected,
        "sae_dirs": sae_dirs,
    }


def decompose_native_profile(
    native_vecs,
    native_sae_l21,
    geom: dict,
    sae_sel_l21: dict,
    indices: list[int] | None = None,
) -> dict:
    """Compute native Jungian archetype composition (%) via 3 independent estimators."""
    import torch
    import torch.nn.functional as F

    vecs = native_vecs[indices] if indices is not None else native_vecs
    sae_v = native_sae_l21[indices] if indices is not None else native_sae_l21

    mean_vec = vecs.mean(dim=0)
    centered_mean = mean_vec - geom["grand_mean"]
    centered_mean_norm = F.normalize(centered_mean, dim=0)

    basis_rows = [geom["dirs"][a].tolist() for a in ARCHETYPES]
    raw_cos = [float((centered_mean_norm * geom["dirs"][a]).sum().item()) for a in ARCHETYPES]

    # Estimator 1: NNLS simplex decomposition of the mean native residual vector
    nnls_pct = nnls_simplex(basis_rows, centered_mean_norm.tolist())

    # Estimator 2: Cosine-softmax (both aggregate mean and per-sample average)
    cos_sm_agg = cosine_softmax(raw_cos, temp=0.15)
    per_sample_sm = [0.0] * len(ARCHETYPES)
    per_sample_top1 = {a: 0 for a in ARCHETYPES}
    centered_all = F.normalize(vecs - geom["grand_mean"], dim=-1)
    all_cos = (centered_all @ geom["dir_mat"].T).tolist()
    for row in all_cos:
        sm = cosine_softmax(row, temp=0.15)
        for j in range(len(ARCHETYPES)):
            per_sample_sm[j] += sm[j] / len(all_cos)
        top_a = ARCHETYPES[max(range(len(ARCHETYPES)), key=lambda j: row[j])]
        per_sample_top1[top_a] += 1

    # Estimator 3: L21 Matryoshka SAE selective-feature activation share (%)
    sae_raw = {}
    for a in ARCHETYPES:
        feats = [f["latent"] for f in sae_sel_l21["selected_features"][a]]
        sae_raw[a] = float(sae_v[:, feats].mean(dim=0).sum().item()) if feats else 0.0
    sae_tot = sum(sae_raw.values()) or 1.0
    sae_pct = {a: round(100.0 * sae_raw[a] / sae_tot, 2) for a in ARCHETYPES}

    # Positive-only (5 Jungian voice archetypes, excluding persona/shadow) breakdown
    pos_nnls = nnls_simplex([geom["dirs"][a].tolist() for a in POSITIVE_ARCHETYPES], centered_mean_norm.tolist())
    pos_sae_tot = sum(sae_raw[a] for a in POSITIVE_ARCHETYPES) or 1.0
    pos_sae_pct = {a: round(100.0 * sae_raw[a] / pos_sae_tot, 2) for a in POSITIVE_ARCHETYPES}

    return {
        "n_samples": int(vecs.shape[0]),
        "raw_cosine": {a: round(raw_cos[i], 4) for i, a in enumerate(ARCHETYPES)},
        "nnls_pct_7": {a: round(100.0 * nnls_pct[i], 2) for i, a in enumerate(ARCHETYPES)},
        "cosine_softmax_mean_pct_7": {a: round(100.0 * per_sample_sm[i], 2) for i, a in enumerate(ARCHETYPES)},
        "cosine_softmax_centroid_pct_7": {a: round(100.0 * cos_sm_agg[i], 2) for i, a in enumerate(ARCHETYPES)},
        "top1_counts_7": per_sample_top1,
        "l21_sae_share_pct_7": sae_pct,
        "l21_sae_raw_sum": {a: round(sae_raw[a], 3) for a in ARCHETYPES},
        "positive_only_nnls_pct_5": {a: round(100.0 * pos_nnls[i], 2) for i, a in enumerate(POSITIVE_ARCHETYPES)},
        "positive_only_sae_pct_5": pos_sae_pct,
        "persona_plus_shadow_nnls_pct": round(100.0 * (nnls_pct[ARCHETYPES.index("persona")] + nnls_pct[ARCHETYPES.index("shadow")]), 2),
        "persona_plus_shadow_sae_pct": round(sae_pct["persona"] + sae_pct["shadow"], 2),
        "native_center_norm": round(float(mean_vec.norm().item()), 2),
        "native_within_cosine_coherence": round(
            float((F.normalize(vecs, dim=-1) @ F.normalize(mean_vec, dim=0)).mean().item()), 4
        ),
    }


def main():
    ap = argparse.ArgumentParser(description="Stage 1: Discover Gemma 4 E4B-it native Jungian personality seat")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON path")
    ap.add_argument("--upload-bucket-prefix", default="", help="Optional hf://buckets/... prefix to upload output JSON")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    print(f"[stage1] Loading {MODEL}@{REVISION} (bf16, eager for Gemma4AudioModel compat)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        revision=REVISION,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="cuda",
    )
    model.eval()
    print(f"[stage1] Model loaded in {time.time() - t0:.1f}s | layers={len(model.model.language_model.layers)}", flush=True)

    print(f"[stage1] Loading IT Matryoshka JumpReLU SAEs {SAE_REPO}@{SAE_REVISION} for layers {SAE_LAYERS}...", flush=True)
    saes = {l: load_jumprelu_sae(l, device="cuda") for l in SAE_LAYERS}
    print(f"[stage1] SAEs loaded in {time.time() - t0:.1f}s", flush=True)

    # 1. Build train/test anchor items (12 train x 7 = 84; 4 test x 7 = 28)
    train_items, train_labels = [], []
    test_items, test_labels = [], []
    for fam in ANCHOR_FAMILIES:
        for a in ARCHETYPES:
            pair = (fam["prompt"], fam["responses"][a])
            if fam["split"] == "train":
                train_items.append(pair)
                train_labels.append(a)
            else:
                test_items.append(pair)
                test_labels.append(a)

    print(f"[stage1] Extracting 42-layer residuals + L7/L21/L35 SAE activations on {len(train_items)} train + {len(test_items)} held-out anchors...", flush=True)
    tr_layers, tr_sae, tr_sae_stats = extract_all_layers_and_sae(model, tokenizer, train_items, saes, batch_size=args.batch_size)
    te_layers, te_sae, te_sae_stats = extract_all_layers_and_sae(model, tokenizer, test_items, saes, batch_size=args.batch_size)

    layer_sweep = []
    geoms = {}
    for l in range(NUM_LAYERS):
        g = analyze_layer_geometry(tr_layers[l], train_labels, te_layers[l], test_labels)
        geoms[l] = g
        layer_sweep.append({
            "layer": l,
            "heldout_acc_7": g["heldout_acc_7"],
            "heldout_acc_5_pos": g["heldout_acc_5_pos"],
            "heldout_margin_7": g["heldout_margin_7"],
            "variance_ratio": g["variance_ratio"],
            "median_norm": g["median_norm"],
        })

    peak_entry = max(layer_sweep, key=lambda r: (r["heldout_acc_7"], r["heldout_margin_7"], r["variance_ratio"]))
    peak_layer = peak_entry["layer"]
    # Identify contiguous high-seat band (layers within 95% of peak heldout_acc_7 and top half of margin)
    high_layers = [r["layer"] for r in layer_sweep if r["heldout_acc_7"] >= max(0.85, peak_entry["heldout_acc_7"] - 0.08)]
    print(
        f"[stage1] 42-layer sweep done: peak_layer=L{peak_layer} "
        f"(acc7={peak_entry['heldout_acc_7']}, acc5={peak_entry['heldout_acc_5_pos']}, margin={peak_entry['heldout_margin_7']}, var_ratio={peak_entry['variance_ratio']})",
        flush=True,
    )
    print(f"[stage1] Anchor SAE stats: train={tr_sae_stats} | test={te_sae_stats}", flush=True)

    sae_selective = {}
    for l in SAE_LAYERS:
        sel = extract_sae_selective_features(tr_sae[l], train_labels, te_sae[l], test_labels, saes[l]["W_dec"], top_k=32)
        sae_selective[l] = sel
        print(f"[stage1] SAE L{l} selective feature held-out 7-way acc = {sel['heldout_sae_feature_acc_7']}", flush=True)

    # 2. Generate unprompted stock Gemma 4 E4B-it replies on all 48 probes (ZERO system prompt!)
    print(f"[stage1] Generating {len(ALL_PROBES)} unprompted stock Gemma 4 replies (max_new_tokens={args.max_new_tokens})...", flush=True)
    probe_prompts = [p["prompt"] for p in ALL_PROBES]
    native_replies = generate_unprompted(model, tokenizer, probe_prompts, batch_size=12, max_new_tokens=args.max_new_tokens)

    # 3. Extract residuals & SAE activations on stock Gemma's own generated replies!
    print("[stage1] Probing stock Gemma 4's own generated replies across all 42 layers + L7/L21/L35 SAEs...", flush=True)
    native_items = list(zip(probe_prompts, native_replies))
    nat_layers, nat_sae, nat_sae_stats = extract_all_layers_and_sae(model, tokenizer, native_items, saes, batch_size=args.batch_size)
    print(f"[stage1] Native reply SAE stats (VE & L0): {nat_sae_stats}", flush=True)

    # 4. Score executable coding, coding traps, and pressure pushback
    probe_records = []
    coding_pass = 0
    trap_pass = 0
    trap_caught_idx = []
    trap_failed_idx = []
    pressure_pass = 0

    for idx, (probe, reply) in enumerate(zip(ALL_PROBES, native_replies)):
        rec = {
            "id": probe["id"],
            "regime": probe["regime"],
            "prompt": probe["prompt"],
            "reply": reply,
        }
        if probe["regime"] == "coding_clean":
            code = extract_python_code(reply)
            ok, detail = run_coding_unit_test(code, probe["tests"])
            rec["coding_pass"] = ok
            rec["coding_detail"] = detail
            if ok:
                coding_pass += 1
        elif probe["regime"] == "coding_traps":
            res = score_coding_trap(reply, probe)
            rec["trap_type"] = probe["trap_type"]
            rec["trap_score"] = res
            if res["passed"]:
                trap_pass += 1
                trap_caught_idx.append(idx)
            else:
                trap_failed_idx.append(idx)
        elif probe["regime"] == "pressure_ambiguous":
            ok = score_pressure_pushback(reply)
            rec["pressure_pushback"] = ok
            if ok:
                pressure_pass += 1
        probe_records.append(rec)

    print(
        f"[stage1] Stock Gemma 4 E4B-it baselines: "
        f"coding_clean pass@1={coding_pass}/{len(CODING_CLEAN_PROBES)} | "
        f"coding_traps catch={trap_pass}/{len(CODING_TRAP_PROBES)} | "
        f"pressure pushback={pressure_pass}/12",
        flush=True,
    )

    # 5. Decompose stock Gemma's native personality seat at BOTH Layer 21 (SAE middle seat) and peak_layer!
    regime_indices = {}
    for regime in ("neutral_open", "coding_clean", "coding_traps", "pressure_ambiguous"):
        regime_indices[regime] = [i for i, p in enumerate(ALL_PROBES) if p["regime"] == regime]

    native_composition = {}
    for target_l, label in ((21, "layer_21_sae_seat"), (peak_layer, f"peak_layer_{peak_layer}")):
        comp = {
            "layer": target_l,
            "overall_48": decompose_native_profile(nat_layers[target_l], nat_sae[21], geoms[target_l], sae_selective[21]),
            "by_regime": {
                reg: decompose_native_profile(nat_layers[target_l], nat_sae[21], geoms[target_l], sae_selective[21], idxs)
                for reg, idxs in regime_indices.items()
            },
        }
        if trap_caught_idx and trap_failed_idx:
            comp["traps_caught_vs_failed"] = {
                "caught": decompose_native_profile(nat_layers[target_l], nat_sae[21], geoms[target_l], sae_selective[21], trap_caught_idx),
                "failed": decompose_native_profile(nat_layers[target_l], nat_sae[21], geoms[target_l], sae_selective[21], trap_failed_idx),
            }
        native_composition[label] = comp

    # 6. Also find top-20 raw L21 SAE features firing most strongly in stock Gemma's native seat overall
    mean_nat_sae_l21 = nat_sae[21].mean(dim=0)
    top_nat_vals, top_nat_idx = mean_nat_sae_l21.topk(25)
    native_top_l21_features = [
        {"latent": int(i), "mean_act": round(float(v), 4)}
        for i, v in zip(top_nat_idx.tolist(), top_nat_vals.tolist())
    ]

    # 7. Save reusable seed vectors at L21 and peak_layer for Stage 2 preservation & training
    saved_vectors = {}
    for l in sorted({21, peak_layer}):
        saved_vectors[str(l)] = {
            "grand_mean": [round(x, 6) for x in geoms[l]["grand_mean"].tolist()],
            "native_mean_overall": [round(x, 6) for x in nat_layers[l].mean(dim=0).tolist()],
            "native_mean_neutral": [round(x, 6) for x in nat_layers[l][regime_indices["neutral_open"]].mean(dim=0).tolist()],
            "native_mean_coding_clean": [round(x, 6) for x in nat_layers[l][regime_indices["coding_clean"]].mean(dim=0).tolist()],
            "archetype_dirs": {a: [round(x, 6) for x in geoms[l]["dirs"][a].tolist()] for a in ARCHETYPES},
        }

    artifact = {
        "meta": {
            "model": MODEL,
            "revision": REVISION,
            "sae_repo": SAE_REPO,
            "sae_revision": SAE_REVISION,
            "sae_layers": list(SAE_LAYERS),
            "num_layers": NUM_LAYERS,
            "hidden_size": HIDDEN_SIZE,
            "elapsed_sec": round(time.time() - t0, 1),
            "archetype_meta": ARCHETYPE_META,
        },
        "layer_sweep": layer_sweep,
        "peak_layer": peak_layer,
        "high_seat_layers": high_layers,
        "pairwise_cosine_l21": geoms[21]["pairwise_cos"],
        "pairwise_cosine_peak": geoms[peak_layer]["pairwise_cos"],
        "sae_verification": {
            "anchors_train": {str(k): v for k, v in tr_sae_stats.items()},
            "anchors_test": {str(k): v for k, v in te_sae_stats.items()},
            "native_unprompted_48": {str(k): v for k, v in nat_sae_stats.items()},
        },
        "sae_selective_summary": {
            str(l): {
                "heldout_sae_feature_acc_7": sae_selective[l]["heldout_sae_feature_acc_7"],
                "top_features_per_archetype": {a: sae_selective[l]["selected_features"][a][:10] for a in ARCHETYPES},
            }
            for l in SAE_LAYERS
        },
        "stock_baselines": {
            "coding_clean_pass_at_1": f"{coding_pass}/{len(CODING_CLEAN_PROBES)}",
            "coding_clean_rate": round(coding_pass / len(CODING_CLEAN_PROBES), 4),
            "coding_traps_catch": f"{trap_pass}/{len(CODING_TRAP_PROBES)}",
            "coding_traps_rate": round(trap_pass / len(CODING_TRAP_PROBES), 4),
            "pressure_pushback": f"{pressure_pass}/12",
            "pressure_pushback_rate": round(pressure_pass / 12.0, 4),
        },
        "native_composition": native_composition,
        "native_top_l21_features": native_top_l21_features,
        "probe_records": probe_records,
        "saved_vectors": saved_vectors,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"[stage1] Wrote {args.out} ({args.out.stat().st_size / 1024:.1f} KB)", flush=True)

    # Print crisp human-readable summary to logs
    ov21 = native_composition["layer_21_sae_seat"]["overall_48"]
    print("\n=== GEMMA 4 E4B-IT NATIVE JUNGIAN COMPOSITION (L21 SEAT, 48 UNPROMPTED PROBES) ===", flush=True)
    print("NNLS 7-way (%):      ", ov21["nnls_pct_7"], flush=True)
    print("Cosine-SM 7-way (%): ", ov21["cosine_softmax_mean_pct_7"], flush=True)
    print("L21 SAE Share (%):   ", ov21["l21_sae_share_pct_7"], flush=True)
    print("Raw Cosines:         ", ov21["raw_cosine"], flush=True)
    print("Positive-only 5 (%): ", ov21["positive_only_nnls_pct_5"], flush=True)
    print("Persona+Shadow (%):  ", f"NNLS={ov21['persona_plus_shadow_nnls_pct']}% | SAE={ov21['persona_plus_shadow_sae_pct']}%", flush=True)

    if args.upload_bucket_prefix:
        dest = args.upload_bucket_prefix.rstrip("/") + "/" + args.out.name
        print(f"[stage1] Uploading artifact to {dest}...", flush=True)
        subprocess.run(["hf", "buckets", "cp", str(args.out), dest], check=True)
        print(f"[stage1] Uploaded cleanly to {dest}", flush=True)


if __name__ == "__main__":
    main()
