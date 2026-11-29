#!/bin/bash
# C2: isolated Python 3.10 env for Seed-VC on Colab (torch 2.4.0 cu121, pins from requirements.txt minus GUI/ASR extras)
# Note: Colab sets UV_SYSTEM_PYTHON=true, so every uv pip call must name --python explicitly.
set -x
export UV_SYSTEM_PYTHON=false
cd /content/duet
date
test -x /content/duet/svenv/bin/python || uv venv --python 3.10 /content/duet/svenv || exit 1
PY=/content/duet/svenv/bin/python
uv pip install --python $PY torch==2.4.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121 || exit 2
uv pip install --python $PY scipy==1.13.1 librosa==0.10.2 "huggingface-hub>=0.28.1,<1.0" munch==4.0.0 einops==0.8.0 \
  descript-audio-codec==1.0.0 pydub==0.25.1 transformers==4.46.3 soundfile==0.12.1 numpy==1.26.4 \
  hydra-core==1.3.2 pyyaml python-dotenv accelerate || exit 3
uv pip install --python $PY resemblyzer "setuptools<81" || echo "resemblyzer failed (optional)"  # resemblyzer imports pkg_resources
cd /content/duet && (test -d seed-vc || git clone --depth 1 https://github.com/Plachtaa/seed-vc.git)
$PY -c "import torch, torchaudio, transformers; print(torch.__version__, torch.cuda.is_available(), torchaudio.__version__, transformers.__version__)"
date
echo ENV_OK
