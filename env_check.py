import json
import os
import platform
import sys

import captum
import torch
import torchvision

res = {
    "python": sys.version.split()[0],
    "python_executable": sys.executable,
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "captum": captum.__version__,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "processor": platform.processor(),
    "mps_available": bool(torch.backends.mps.is_available()),
}

os.makedirs("outputs", exist_ok=True)
with open("outputs/env.json", "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False))
