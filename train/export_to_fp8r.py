"""A BF16 inference export (`flux-action export-checkpoint`) or hub `variants/gd` -> a native fp8r package directory.

    python -I train/export_to_fp8r.py <export_dir> <package_dir>
    python -I train/export_to_fp8r.py --swap-heads <export_dir> <base_fp8r_package_dir> <package_dir>

The DiT goes through fp8r_quantize.quantize; config.json (or config.native.json, which the loader prefers) is rewritten
with quantization "fp8r", and manifest.json is rewritten with the new hashes, as the hub's `variants/gd-fp8r` lays it
out. Processor json files and anything else small are carried over unchanged, except README.md, lora.json and the
BF16 config.native.json.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fp8r_quantize import quantize

SKIP = {"model.safetensors", "manifest.json", "config.json", "config.native.json", "README.md", "lora.json"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def convert(src, dst):
    src, dst = Path(src), Path(dst)
    config = json.loads(next(p for p in (src / "config.native.json", src / "config.json") if p.is_file()).read_text())
    assert config.get("quantization") is None and config["torch_dtype"] == "bfloat16", "source is not a BF16 export"
    # A raw training export has no sampler; the image would build and then fail at server start.
    missing = [k for k in ("sampler", "num_inference_steps", "guidance_scale") if config.get(k) is None]
    if missing:
        sys.exit(f"{src}: config lacks {missing}; run train/export_preset.sh on the export first")
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.name not in SKIP:
            shutil.copy(p, dst / p.name)
    quantize(str(src / "model.safetensors"), str(dst / "model.safetensors"))
    (dst / "model.safetensors").chmod(0o644)
    config["quantization"] = "fp8r"
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    manifest = {
        "format_version": 1,
        "kind": "policy_export",
        "weight_profile": "model",
        "sha256": {name: sha256(dst / name) for name in ("config.json", "model.safetensors")},
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{dst}: model.safetensors sha256 {manifest['sha256']['model.safetensors']}")


def swap_heads(src, base, dst, prefix="dit.final_layer.action_prediction_droid."):
    """The fp8r package `base` with only the tensors under `prefix` taken from the BF16 export `src`.

    A head-only fine-tune leaves the backbone untouched, so the shipped backbone stays bit-identical to the released
    package (re-quantising a dequantised copy would not be) and the package keeps its own config and sampler.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from fp8r_quantize import dequantise

    src, base, dst = Path(src), Path(base), Path(dst)
    if dst.exists():
        sys.exit(f"{dst} exists")
    with safe_open(base / "model.safetensors", "pt") as b, safe_open(src / "model.safetensors", "pt") as s:
        meta = b.metadata()
        out = {k: b.get_tensor(k) for k in b.keys()}
        swapped = [k for k in out if k.startswith(prefix)]
        assert swapped, f"no tensor under {prefix} in {base}"
        for k in swapped:
            t = s.get_tensor(k)
            assert t.shape == out[k].shape and t.dtype == out[k].dtype, f"{k}: {t.dtype}{tuple(t.shape)} vs base"
            out[k] = t
        # Anything the fine-tune moved outside `prefix` (time_in in a FREEZE_TRUNK arm, say) would be dropped silently:
        # refuse instead. FP8 rows are compared after dequantisation, within the BF16 rounding of the training start.
        moved = []
        for k in s.keys():
            if k.startswith(prefix) or k not in out:
                continue
            t = s.get_tensor(k).float()
            if out[k].dtype == torch.float8_e4m3fn:
                ref = dequantise(b, k)
                if not torch.allclose(t, ref, rtol=2**-7, atol=1e-6):
                    moved.append(k)
            elif not torch.equal(t, out[k].float()):
                moved.append(k)
        if moved:
            sys.exit(f"{src} changed {len(moved)} tensors outside {prefix}, e.g. {moved[:3]}; not a head-only export")
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for p in sorted(base.iterdir()):
        if p.is_file() and p.name not in ("model.safetensors", "manifest.json"):
            shutil.copy(p, tmp / p.name)
    save_file(out, str(tmp / "model.safetensors"), metadata=meta)
    (tmp / "model.safetensors").chmod(0o644)
    manifest = json.loads((base / "manifest.json").read_text())
    # Every file the released manifest hashes keeps its entry, refreshed from the copy in the package.
    manifest["sha256"] = {name: sha256(tmp / name) for name in manifest["sha256"]}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.rename(dst)
    print(
        f"{dst}: {len(swapped)} tensors from {src}; model.safetensors sha256 {manifest['sha256']['model.safetensors']}"
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--swap-heads"]:
        if len(sys.argv) != 5:
            sys.exit("usage: export_to_fp8r.py --swap-heads <export_dir> <base_fp8r_package_dir> <package_dir>")
        swap_heads(*sys.argv[2:5])
    elif len(sys.argv) == 3 and not sys.argv[1].startswith("--"):
        convert(*sys.argv[1:3])
    else:
        sys.exit(__doc__)
