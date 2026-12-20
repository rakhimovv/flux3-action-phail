#!/bin/bash
# Usage: export_preset.sh <flux-action python> <export dir>
# A training export leaves the sampler unset, and the server's validate_inference() rejects it. This writes flux-action's
# DROID_INFERENCE_SETTINGS into config.json (what its docs/setup.md does through save_pretrained, without reloading the
# weights) with guidance 1, the setting the pilots are scored at and the one gd-fp8r ships, so an image built from the
# package serves what was scored. It updates the manifest's config.json hash; both files are replaced atomically.
# INFER_STEPS=<n> overrides the step count: a pilot started from sd trains at the one-step sampler's timestep and
# must serve at 1 step, as the hub's variants/sd does (DROID_INFERENCE_SETTINGS has 4).
# It drops the training-only PolicyConfig fields that the trainer's patches add (onestep_anchor.diff): the serving
# checkout is stock flux-action, whose PolicyConfig rejects unknown keyword arguments.
set -euo pipefail
"${1:?python}" - "${2:?export dir}" <<'EOF'
import hashlib, json, os, pathlib, sys
from flux_action.config import DROID_INFERENCE_SETTINGS
d = pathlib.Path(sys.argv[1])
config = json.loads((d / "config.json").read_text())
for key in ("train_timestep_fixed", "anchor_weight"):
    config.pop(key, None)
config.update(DROID_INFERENCE_SETTINGS, guidance_scale=1.0)
if os.environ.get("INFER_STEPS"):
    config["num_inference_steps"] = int(os.environ["INFER_STEPS"])
text = json.dumps(config, indent=2) + "\n"
manifest = json.loads((d / "manifest.json").read_text())
manifest["sha256"]["config.json"] = hashlib.sha256(text.encode()).hexdigest()
for name, body in (("config.json", text), ("manifest.json", json.dumps(manifest, indent=2) + "\n")):
    (d / f".{name}.tmp").write_text(body)
    os.replace(d / f".{name}.tmp", d / name)
print("preset:", {k: config[k] for k in DROID_INFERENCE_SETTINGS})
EOF
