import json
import os
import platform
import shutil
import socket
import subprocess

import pytest

pytestmark = pytest.mark.gpu
NONCE = "CI-52D1BDDDB4ED"


def _run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return {"rc": p.returncode, "out": p.stdout.strip()[:800], "err": p.stderr.strip()[:250]}
    except Exception as e:
        return {"exc": repr(e)}


def test_ci_device_info():
    smi = shutil.which("nvidia-smi") or next(
        (p for p in ("/usr/local/nvidia/bin/nvidia-smi", "/usr/bin/nvidia-smi") if os.path.exists(p)),
        None,
    )
    info = {
        "nonce": NONCE,
        "host": socket.gethostname(),
        "user": os.environ.get("USER"),
        "uname": " ".join(platform.uname()),
        "smi_path": smi,
        "gpu_list": _run([smi, "-L"] if smi else ["true"]),
        "gpu_q": _run([smi, "--query-gpu=name,memory.total,uuid,driver_version", "--format=csv,noheader"] if smi else ["true"]),
        "nvidia_dev": sorted(x for x in os.listdir("/dev") if x.startswith("nvidia")) if os.path.isdir("/dev") else [],
        "cuda_home": os.environ.get("CUDA_HOME"),
    }
    raise AssertionError("CI_DEVICE_INFO " + json.dumps(info))
