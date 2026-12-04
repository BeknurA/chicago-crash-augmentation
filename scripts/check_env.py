"""Environment check: Python packages, CUDA and the working directory.

Usage:
    python scripts/check_env.py            # WORKDIR defaults to ./work
    WORKDIR=/path/to/work python scripts/check_env.py
"""
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = ["numpy", "pandas", "pyarrow", "scikit-learn", "imbalanced-learn", "xgboost",
            "lightgbm", "torch", "ctgan", "matplotlib", "joblib"]
problems = 0
print("Python", sys.version.split()[0], "|", platform.platform())
for pkg in PACKAGES:
    try:
        print(f"[ok] {pkg:17s} {version(pkg)}")
    except PackageNotFoundError:
        print(f"[!!] {pkg:17s} not installed")
        problems += 1

try:
    import torch
    if torch.cuda.is_available():
        x = torch.randn(4096, 4096, device="cuda")
        torch.cuda.synchronize()
        t = time.time()
        (x @ x).sum().item()
        torch.cuda.synchronize()
        print(f"[ok] GPU {torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda}, matmul {1000 * (time.time() - t):.0f} ms")
    else:
        print("[!!] torch does not see a GPU; generators will train on the CPU (install the CUDA build of torch)")
except Exception as e:  # noqa: BLE001
    print("[!!] torch:", e)
    problems += 1

wd = Path(os.environ.get("WORKDIR", "work"))
wd.mkdir(parents=True, exist_ok=True)
try:
    (wd / "_write_test.tmp").write_text("ok")
    (wd / "_write_test.tmp").unlink()
    print(f"[ok] working directory {wd.resolve()} is writable")
except OSError as e:
    print("[!!] working directory is not writable:", e)
    problems += 1
print("data file present" if (wd / "crashes.parquet").exists() else "data will be downloaded on the first notebook run")
print("ready" if problems == 0 else f"{problems} problem(s), see lines marked [!!]")
