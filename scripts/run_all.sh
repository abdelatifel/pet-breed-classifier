#!/usr/bin/env bash
# Train and evaluate. About 25-35 minutes on a free Colab T4.
set -euo pipefail
python -m petcls.train --epochs-head 3 --epochs-full 8
python -m petcls.evaluate --checkpoint outputs/resnet50_pets.pt
