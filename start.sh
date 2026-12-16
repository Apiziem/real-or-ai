#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONNOUSERSITE=1
case "$(uname -s):$(uname -m)" in
  Linux:x86_64)
    target=uv-x86_64-unknown-linux-gnu
    hash=db8179fffd97b7557b9a519bae82eaa4f499b02ef546f738a35e74e26c47e6b7
    cpu_index=1 ;;
  Darwin:arm64)
    target=uv-aarch64-apple-darwin
    hash=5f0d9d14b17ba3f0af4602a7a5a2e4faececf0a9463736cf8e6269c49569b2fa
    cpu_index=0 ;;
  *)
    echo "Supported systems: Linux x86_64 and macOS Apple Silicon. Windows x64: START.bat."
    exit 1 ;;
esac
mkdir -p .realai
if [[ ! -x .realai/uv ]]; then
  echo "Downloading verified uv runtime manager..."
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  curl -fL --retry 2 "https://github.com/astral-sh/uv/releases/download/0.8.24/$target.tar.gz" -o "$tmp/uv.tar.gz"
  if command -v sha256sum >/dev/null; then
    actual=$(sha256sum "$tmp/uv.tar.gz" | cut -d' ' -f1)
  else
    actual=$(shasum -a 256 "$tmp/uv.tar.gz" | cut -d' ' -f1)
  fi
  [[ "$actual" == "$hash" ]] || { echo "uv checksum mismatch"; exit 1; }
  tar -xzf "$tmp/uv.tar.gz" -C "$tmp"
  cp "$tmp/$target/uv" .realai/uv
  chmod +x .realai/uv
  rm -rf "$tmp"
  trap - EXIT
fi
export UV_PYTHON_INSTALL_DIR="$PWD/.realai/python"
export UV_CACHE_DIR="$PWD/.realai/cache"
export UV_NO_PROGRESS=1
if [[ ! -f .realai/installed-v1 ]]; then
  echo "Installing Python and CPU packages. This can take several minutes."
  .realai/uv venv --clear --python 3.12 --managed-python .realai/venv
  if [[ "$cpu_index" == 1 ]]; then
    .realai/uv pip install --python .realai/venv/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
  fi
  .realai/uv pip install --python .realai/venv/bin/python -r requirements.txt
  touch .realai/installed-v1
fi
exec .realai/venv/bin/python launcher.py "$@"
