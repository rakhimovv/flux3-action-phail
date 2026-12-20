"""BF16 DiT safetensors -> the vendor's rowwise FP8 (fp8r) layout, and a tensor-by-tensor diff of two fp8r files.

    python -I train/fp8r_quantize.py quantize variants/gd/model.safetensors out/model.safetensors
    python -I train/fp8r_quantize.py compare ours/model.safetensors variants/gd-fp8r/model.safetensors
    python -I train/fp8r_quantize.py dequantize variants/sd-fp8r/model.safetensors sd_nodit.safetensors

Rule (flux_action.models.transformer_inf_fp8r._is_native_fp8r_weight and _quantize_fp8r): a rank-2 `.weight` outside
the action-head families is stored as E4M3FN rows plus an FP32 `<module>.weight_scale` of shape [rows]; every other
tensor is copied unchanged. The stored scale is fp32(absmax(row) * (1/448)), clamped at 1e-12 (what the vendor's
`absmax / 448.0` gives on CUDA, which multiplies by the reciprocal; bit-equal to the vendor's on every row). The payload
is the float64 quotient row / (absmax / 448) rounded to E4M3FN: fewer tie flips against the vendor than dividing by
the stored fp32 scale. Dequantisation is `payload.float() * scale[:, None]`.
Runs on CPU; the DiT keys carry a `dit.` prefix.
"""

import argparse

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BF16_PREFIXES = tuple(
    f"{group}.{stream}"
    for group in ("emb_in", "early_stream_modulations", "single_stream_modulations", "final_layer")
    for stream in ("action_prediction_droid", "action_prediction_droid_cond")
)
METADATA = {
    "scale_convention": "weight.float() * weight_scale[:, None]",
    "quantization": "kirschkern_fp8r_e4m3fn",
    "format": "pt",
    "droid_bf16_policy": "four action_prediction_droid module families and all non-rank-2 weights",
}


def is_fp8r_weight(key, tensor):
    name = key.removeprefix("dit.")
    return name.endswith(".weight") and tensor.ndim == 2 and not name.startswith(BF16_PREFIXES)


def quantize_rows(weight):
    assert weight.dtype == torch.bfloat16 and weight.is_contiguous()
    rows = weight.float()
    amax = rows.abs().amax(dim=1)
    scale = (amax * (1 / 448.0)).clamp(min=1e-12)
    exact = (amax.double() / 448.0).clamp(min=1e-12)
    return (rows.double() / exact[:, None]).float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn), scale


def quantize(src, dst):
    out = {}
    with safe_open(src, "pt") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            if is_fp8r_weight(key, tensor):
                out[key], out[key.removesuffix(".weight") + ".weight_scale"] = quantize_rows(tensor)
            else:
                out[key] = tensor
    save_file(out, dst, metadata=METADATA)
    n = sum(k.endswith(".weight_scale") for k in out)
    print(f"{src}: {len(out) - n} tensors in, {n} quantised -> {dst}")


def dequantise(f, key):
    return f.get_tensor(key).float() * f.get_tensor(key.removesuffix(".weight") + ".weight_scale")[:, None]


def dequantize(src, dst):
    """fp8r file -> BF16 trainer start weights: payloads dequantised, scales dropped, `dit.` prefix stripped.

    The step-distilled variant is published only as fp8r, so a fine-tune from it starts from these weights; the
    action heads are BF16 in the package and come through unchanged.
    """
    out = {}
    with safe_open(src, "pt") as f:
        for key in f.keys():
            if key.endswith(".weight_scale"):
                continue
            tensor = f.get_tensor(key)
            if tensor.dtype == torch.float8_e4m3fn:
                tensor = dequantise(f, key).to(torch.bfloat16)
            out[key.removeprefix("dit.")] = tensor
    save_file(out, dst)
    print(f"{src}: {len(out)} tensors -> {dst}")


def compare(path_a, path_b):
    bad = 0
    with safe_open(path_a, "pt") as a, safe_open(path_b, "pt") as b:
        keys_a, keys_b = set(a.keys()), set(b.keys())
        for side, only in (("a", keys_a - keys_b), ("b", keys_b - keys_a)):
            print(f"keys only in {side}: {len(only)} {sorted(only)[:3]}")
            bad += len(only)
        n_fp8 = n_scale = n_other = 0
        equal_bytes = total_bytes = 0
        scale_rel = deq = 0.0
        other_diff = 0.0
        for key in sorted(keys_a & keys_b):
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.dtype != y.dtype or x.shape != y.shape:
                print(f"dtype/shape mismatch {key}: {x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}")
                bad += 1
            elif x.dtype == torch.float8_e4m3fn:
                n_fp8 += 1
                xb, yb = x.view(torch.uint8), y.view(torch.uint8)
                equal_bytes += int((xb == yb).sum())
                total_bytes += xb.numel()
                deq = max(deq, float((dequantise(a, key) - dequantise(b, key)).abs().max()))
            elif key.endswith(".weight_scale"):
                n_scale += 1
                scale_rel = max(scale_rel, float(((x - y).abs() / y.abs().clamp(min=1e-30)).max()))
            else:
                n_other += 1
                other_diff = max(other_diff, float((x.float() - y.float()).abs().max()))
    print(
        f"fp8 payloads {n_fp8}: bytes equal {equal_bytes}/{total_bytes} = {equal_bytes / max(total_bytes, 1):.9f}, "
        f"max abs dequantised diff {deq:.6g}"
    )
    print(f"scales {n_scale}: max rel diff {scale_rel:.6g}")
    print(f"other tensors {n_other}: max abs diff {other_diff:.6g}")
    print(f"key/dtype/shape mismatches: {bad}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    modes = {"quantize": quantize, "dequantize": dequantize, "compare": compare}
    for name in modes:
        p = sub.add_parser(name)
        p.add_argument("first")
        p.add_argument("second")
    args = parser.parse_args()
    modes[args.mode](args.first, args.second)
