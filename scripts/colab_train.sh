#!/usr/bin/env bash
# UNTESTED (the Colab CLI was not authenticated on the build machine; see docs/SETUP_CLOUD.md).
# Train the ResNet-18 / MobileNet variants on a Colab GPU via the official google-colab-cli (run from WSL).
set -euo pipefail
cd "$(dirname "$0")/.."
tar czf /tmp/adaptedge_code.tgz adaptedge configs pyproject.toml outputs/manifest.csv
colab new --gpu "${GPU:-T4}"
colab upload /tmp/adaptedge_code.tgz /content/
colab exec "cd /content && tar xzf adaptedge_code.tgz && pip -q install opencv-python-headless onnx onnxruntime lightgbm"
# The VisA pcb1 range is fetched on the VM (fast network), then cached at 512 px like locally.
colab upload scripts/fetch_visa_range.py /content/scripts/
colab exec "cd /content && python scripts/fetch_visa_range.py data/raw && python -m adaptedge extract --archive data/raw/visa_pcb1_range.tar && python -m adaptedge prepare"
colab exec "cd /content && python -m adaptedge train --arch resnet18 --out outputs/runs/resnet_colab --epochs 20 --device cuda"
colab download /content/outputs/runs/resnet_colab ./outputs/runs/
colab stop
