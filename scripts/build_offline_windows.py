"""Build and smoke-test a relocatable Windows x64 release; run on Windows only."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release-dist"
REVISION = "a6661e07d38f1a097bba07ca9415538819278f09"
FILES = {
    "config.json": "387db82fa816d35c202b48359f6e91ee951990d77ed67fbcbe408e5f440071b9",
    "preprocessor_config.json": "445c77049d082004aa07593344d5e1f521f1198228bf586196f70ce7ae021414",
    "model.safetensors": "4f5d0d4e8e6475faccca9385a2869648bb1f18d3f64c0239ad2bca909d3adc50",
}


def run(*args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    if sys.platform != "win32" or platform.machine().upper() not in ("AMD64", "X86_64"):
        raise SystemExit("Build on a Windows x64 machine.")
    OUT.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1", UV_NO_PROGRESS="1", OMP_NUM_THREADS="2")
    with tempfile.TemporaryDirectory(prefix="realai-build-") as work:
        work = Path(work)
        stage = work / "Real-or-AI"
        stage.mkdir()
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
        for entry in filter(None, tracked):
            if entry.startswith(".github/"):
                continue
            dst = stage / entry
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / entry, dst)

        env["UV_PYTHON_INSTALL_DIR"] = str(work / "managed-python")
        env["UV_CACHE_DIR"] = str(work / "uv-cache")
        run("uv", "python", "install", "3.12", "--no-bin", env=env)
        result = run("uv", "python", "find", "--managed-python", "3.12",
                     env=env, capture_output=True, text=True)
        executable = Path(result.stdout.strip())
        base = Path(run(executable, "-c", "import sys; print(sys.base_prefix)",
                        capture_output=True, text=True, env=env).stdout.strip())
        shutil.copytree(base, stage / "runtime")
        python = stage / "runtime" / "python.exe"
        if not python.is_file():
            raise RuntimeError("Unexpected runtime directory")
        # uv-managed base interpreters are externally managed. Install into the
        # copied application's private site-packages, not the managed base.
        target = stage / "runtime" / "Lib" / "site-packages"
        target.mkdir(parents=True, exist_ok=True)
        wheel = ("torch @ https://download.pytorch.org/whl/cpu/"
                 "torch-2.8.0%2Bcpu-cp312-cp312-win_amd64.whl")
        run("uv", "pip", "install", "--target", target, "--python", python,
            "-r", stage / "requirements.txt", wheel, env=env)
        (stage / "BUILD_INFO.txt").write_text(
            "Source commit: " + subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
            + "Model revision: " + REVISION + "\n", encoding="utf-8")
        run(python, "-c", "import torch; assert torch.version.cuda is None; print(torch.__version__)", env=env)
        # Exact weights are bundled as-is with their notice and license.
        model = stage / "model"
        model.mkdir()
        for name, sha in FILES.items():
            dest = model / name
            url = f"https://huggingface.co/aaronkantrowitz/ai-image-detection/resolve/{REVISION}/{name}"
            print("Downloading", name, flush=True)
            with urllib.request.urlopen(url, timeout=120) as source, dest.open("wb") as target:
                shutil.copyfileobj(source, target)
            if digest(dest) != sha:
                raise RuntimeError(f"Hash mismatch: {name}")

        # Relocation and zero-download test, separate from the build runtime.
        relocated_parent = work / "Portable test with spaces"
        relocated_parent.mkdir()
        stage = Path(shutil.move(stage, relocated_parent / stage.name))
        python = stage / "runtime" / "python.exe"
        offline_env = dict(env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        offline_env.pop("MODEL_PATH", None)
        run(python, stage / "launcher.py", "--offline", "--check", cwd=stage, env=offline_env)
        # Don't ship validation caches or user data.
        for path in (stage / ".realai", stage / "instance"):
            if path.exists():
                shutil.rmtree(path)
        # Preserve Python packages' bundled license/metadata files.
        output = OUT / "Real-or-AI-v0.2.0-Windows-x64-offline.zip"
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=5, allowZip64=True) as archive:
            for path in stage.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    archive.write(path, "/".join((stage.name, *path.relative_to(stage).parts)))
        if output.stat().st_size >= 2 * 1024**3:
            raise RuntimeError("Release asset exceeds the GitHub asset size limit")
        (OUT / (output.name + ".sha256")).write_text(f"{digest(output)}  {output.name}\n", encoding="ascii")
        print(output, output.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
