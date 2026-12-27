#!/usr/bin/env bash
set -Eeuo pipefail
cd "$HOME/paper1-forty-v54"
until ! tmux has-session -t forty-exact-env-v54 2>/dev/null; do sleep 10; done
py=.venv-exact/bin/python
"$py" -c 'import torch; assert torch.__version__=="2.13.0+cu126"; assert torch.cuda.is_available()'
"$py" -m pip install numpy==2.5.4 scipy==1.18.1 opencv-python==5.1.0.95 pandas==3.1.1 scikit-image==0.26.0 ntplib==0.4.0 protobuf==7.36.2 boto3 pyyaml tqdm pillow kornia==0.9.2 matplotlib
"$py" -m pip install 'git+https://github.com/strath-ai/SatelliteCloudGenerator.git@d0787cbdc1b39a7976f89aa085f1430f3207eda6'
PYTHONPATH=repo "$py" - <<'PY'
import importlib.metadata as meta
import json, torch, numpy
from eval_scg_v72 import load_scg
assert torch.__version__ == "2.13.0+cu126" and numpy.__version__ == "2.5.4"
_, scg = load_scg()
print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,numpy=numpy.__version__,gpu=torch.cuda.get_device_name(0),scg=scg)))
PY
"$py" scripts/eval_single_fast_2c1.py --help >/dev/null
"$py" scripts/eval_scg_single_2c2.py --help >/dev/null
touch exact-env.ready
