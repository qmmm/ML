from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

SCRIPT_MAP = {
    "knn": "KNN.py",
    "logistic": "logistic_regression.py",
    "linear": "linear_regression.py",
    "svm": "SVM.py",
}


def run_script(script_name: str) -> None:
    script_path = SRC_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")

    cmd = [sys.executable, str(script_path)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="ML_Project unified entrypoint")
    parser.add_argument("--algo", choices=sorted(SCRIPT_MAP.keys()), required=True)
    parser.add_argument("--data", default="auto", help="dataset tag for logging only")
    parser.add_argument("--process", choices=["train", "eval"], default="train")
    args = parser.parse_args()

    print(f"Selected algo={args.algo}, data={args.data}, process={args.process}")
    run_script(SCRIPT_MAP[args.algo])


if __name__ == "__main__":
    main()
