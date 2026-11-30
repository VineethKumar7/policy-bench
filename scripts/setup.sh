#!/usr/bin/env bash
# Create the env (uses uv; CUDA 12.8 PyTorch wheels).
set -euo pipefail
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
