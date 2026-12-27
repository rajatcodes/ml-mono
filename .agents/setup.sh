#!/usr/bin/env bash
set -euo pipefail

# Strip non-interactive early-return guard from ~/.bashrc so non-interactive shells
# (such as BASH_ENV invocations) load PATH and VIRTUAL_ENV exports.
if [ -f "${HOME}/.bashrc" ]; then
  sed -i '/case \$- in/,/esac/d' "${HOME}/.bashrc" 2>/dev/null || true
else
  touch "${HOME}/.bashrc"
fi

VENV_DIR="${HOME}/.venv"

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 --seed "${VENV_DIR}"
  else
    python3 -m venv "${VENV_DIR}"
  fi
fi

# Auto-detect NVIDIA GPU to select CUDA vs CPU JAX build.
# Pin jax<0.12 for compatibility with flax 0.12.x (jax 0.12 removed _registry from jax._src.tree_util).
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  JAX_PKG="jax[cuda12]>=0.11.1,<0.12"
else
  JAX_PKG="jax>=0.11.1,<0.12"
fi

PACKAGES=(
  "${JAX_PKG}"
  flax
  optax
  orbax-checkpoint
  equinox
  chex
  einops
  jaxtyping
  beartype
  treescope
  grain
  numpy
  scipy
  pandas
  scikit-learn
  pillow
  datasets
  matplotlib
  seaborn
  tqdm
  jupyterlab
  ipykernel
  ipywidgets
  nbconvert
  pytest
)

if command -v uv >/dev/null 2>&1; then
  uv pip install --python "${VENV_DIR}/bin/python" "${PACKAGES[@]}"
else
  "${VENV_DIR}/bin/pip" install --no-input "${PACKAGES[@]}"
fi

# Register Jupyter kernel idempotently
"${VENV_DIR}/bin/python" -m ipykernel install --user --name jax-dl --display-name "Python (JAX DL)"

# Persist virtualenv activation idempotently in ~/.bashrc
grep -qxF "export VIRTUAL_ENV=\"${VENV_DIR}\"" "${HOME}/.bashrc" || echo "export VIRTUAL_ENV=\"${VENV_DIR}\"" >> "${HOME}/.bashrc"
grep -qxF "export PATH=\"${VENV_DIR}/bin:\$PATH\"" "${HOME}/.bashrc" || echo "export PATH=\"${VENV_DIR}/bin:\$PATH\"" >> "${HOME}/.bashrc"
