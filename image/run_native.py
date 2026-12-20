"""Start a local checkpoint on Linux using the pinned image's dependencies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


BASE = "docker.io/positro/flux3-action"
DIGEST = "909aa155295587c0a7e7de2096fc72da19ad780c40919e93dd73a734e4a40bed"
IMAGE = Path(__file__).resolve().parent
LAYER_PATHS = {
    8: "opt/flux-action",
    9: "opt/flux-action",
    17: "positronic",
    31: "positronic",
    32: "positronic",
    34: "opt/hf-home/hub",
    35: "opt/hf-home/hub",
    36: "opt/hf-home/hub",
    37: "opt/hf-home/hub",
}


def matches(path, layer):
    if not path.is_file() or path.stat().st_size != layer["size"]:
        return False
    with path.open("rb") as file:
        return f"sha256:{hashlib.file_digest(file, 'sha256').hexdigest()}" == layer["digest"]


def fetch_layer(work, index, layer):
    archive = work / f"{index}.tar.gz"
    if matches(archive, layer):
        return archive

    with TemporaryDirectory(dir=work, prefix=f"layer-{index}-") as partial:
        download = Path(partial) / "blob"
        for attempt in range(1, 4):
            print(f"Downloading layer {index}, attempt {attempt}", flush=True)
            try:
                with download.open("wb") as file:
                    subprocess.run(
                        ["crane", "blob", f"{BASE}@{layer['digest']}"],
                        stdout=file, timeout=1800, check=True,
                    )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                print(exc, file=sys.stderr, flush=True)
                continue
            if matches(download, layer):
                download.replace(archive)
                return archive
    raise RuntimeError(f"Could not verify layer {index}")


def prepare(work, python):
    runtime = work / "runtime"
    marker = f"{DIGEST}\n{python}\n"
    if runtime.exists():
        if (runtime / ".prepared").read_text() == marker:
            return runtime
        raise ValueError(f"{runtime} was prepared for a different image or interpreter. Choose another --work.")

    manifest = subprocess.check_output(["crane", "manifest", f"{BASE}@sha256:{DIGEST}"], timeout=60)
    if hashlib.sha256(manifest).hexdigest() != DIGEST and manifest.endswith(b"\n"):
        manifest = manifest[:-1]
    if hashlib.sha256(manifest).hexdigest() != DIGEST:
        raise ValueError("The base manifest does not match the pinned digest")
    layers = json.loads(manifest)["layers"]
    if len(layers) != 40:
        raise ValueError("Expected 40 layers in the pinned base image")

    with TemporaryDirectory(dir=work, prefix="runtime-") as temporary:
        unpacked = Path(temporary)
        with ThreadPoolExecutor(max_workers=4) as pool:
            downloads = {index: pool.submit(fetch_layer, work, index, layers[index]) for index in LAYER_PATHS}
            for index, member in LAYER_PATHS.items():
                subprocess.run(
                    ["tar", "--no-same-owner", "--no-same-permissions", "-xzf",
                     str(downloads[index].result()), "-C", str(unpacked), member], check=True,
                )
                print(f"Verified and unpacked layer {index}", flush=True)
        for venv in (unpacked / "positronic/.venv", unpacked / "opt/flux-action/.venv"):
            config = venv / "pyvenv.cfg"
            text = config.read_text()
            if "version_info = 3.12.16" not in text:
                raise ValueError(f"Unexpected Python version in {config}")
            text, count = re.subn(r"^home = .*?$", f"home = {python.parent}", text, flags=re.M)
            if count != 1:
                raise ValueError(f"Missing interpreter directory in {config}")
            config.write_text(text)
            link = venv / "bin/python"
            if not link.is_symlink():
                raise ValueError(f"Expected an interpreter symlink at {link}")
            link.unlink()
            link.symlink_to(python)
        (unpacked / ".prepared").write_text(marker)
        unpacked.rename(runtime)
    return runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="directory for the verified layers and runtime")
    parser.add_argument("--checkpoint", type=Path, help="local ht-6300 checkpoint")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="prepare the runtime without starting the policy")
    mode.add_argument("--check-request", action="store_true", help="send a synthetic request to the running policy")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--backend-port", type=int, default=9000)
    args = parser.parse_args()
    if not (args.prepare_only or args.check_request) and (
        args.checkpoint is None or not (args.checkpoint / "model.safetensors").is_file()
    ):
        parser.error("--checkpoint must contain model.safetensors")
    if sys.version_info[:3] != (3, 12, 16):
        parser.error("Use CPython 3.12.16")

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        runtime = prepare(work, Path(sys.executable).resolve())
        serving = work / "policy-files"
        if not (args.prepare_only or args.check_request or serving.exists()):
            with TemporaryDirectory(dir=work, prefix="serving-") as temporary:
                staged = Path(temporary)
                shutil.copytree(IMAGE / "opt_phail", staged, dirs_exist_ok=True)
                shutil.copytree(IMAGE / "opt_phail_video", staged, dirs_exist_ok=True)
                staged.rename(serving)
    if args.prepare_only:
        print(f"Runtime ready at {runtime}")
        return

    pos = runtime / "positronic"
    flux = runtime / "opt/flux-action"
    env = {name: value for name, value in os.environ.items() if not name.startswith("FLUX_")}
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (pos, pos / "client", pos / "wire", pos / "model_server",
                                           pos / "vocabulary", pos / "evals", flux / "src"))),
        HF_HOME=str(runtime / "opt/hf-home"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        FLUX_GRIP_SNAP="0.30,0.5",
        FLUX_LEAD="mean:2.0",
        FLUX_VIDEO_FRAMES="4",
        FLUX_VIDEO_FRAME_IDX="1,3,5,7",
    )
    interpreter = str(pos / ".venv/bin/python")
    if args.check_request:
        check = IMAGE.parent / "eval/load_test/check_request.py"
        os.execve(interpreter, [interpreter, str(check), "--port", str(args.port)], env)

    checkpoint = args.checkpoint.resolve()
    os.chdir(pos)
    os.execve(interpreter, [
        interpreter, "-P", str(serving / "flux_server.py"), "droid_3cam",
        f"--model.flux_python={flux / '.venv/bin/python'}",
        f"--model.checkpoint={checkpoint}",
        f"--model.backend_port={args.backend_port}",
        "--websocket.served_address.host=127.0.0.1",
        f"--websocket.served_address.port={args.port}",
    ], env)


if __name__ == "__main__":
    main()
