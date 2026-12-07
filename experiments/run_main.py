#!/usr/bin/env python3
"""Run the main experiments with the best MPNet hyperparameters."""

import argparse
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("LightGCN", "SGL", "SGCL")
DATASETS = ("amazon-beauty", "amazon-toys-games", "amazon-tools-home-improvement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(2020, 2025)))
    parser.add_argument("--initializations", nargs="+", default=["llmpro"],
                        choices=("none", "rand", "uni", "var", "llmpro"))
    parser.add_argument("--gpu", default="0", help="physical GPU ID")
    parser.add_argument("--cache-dir", help="optional initialization cache; omit for fresh pretraining")
    parser.add_argument("--dry-run", action="store_true", help="print commands without training")
    args = parser.parse_args()

    hp = json.loads((ROOT / "configs/best_hyperparameters.json").read_text())
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "4"
    env["CUDA_VISIBLE_DEVICES"] = args.gpu

    for model, dataset, initialization, seed in itertools.product(
        args.models, args.datasets, args.initializations, args.seeds
    ):
        cmd = [sys.executable, "-u", "run_recbole.py", f"--model={model}",
               f"--dataset={dataset}", "--config_files=configs/main_experiment.yaml",
               f"--seed={seed}", f"--gpu={args.gpu}",
               f"--suffix=main-{model}-{dataset}-{initialization}-seed{seed}"]
        if initialization != "none":
            cmd.append(f"--opt={initialization}")
        if initialization == "llmpro":
            cfg = hp[model][dataset]
            cmd.extend([f"--ae_tail_power={cfg['p']}",
                        f"--ae_uniform_weight={cfg['lambda_uni']}"])
            if args.cache_dir:
                cmd.extend(["--ae_embedding_cache_dir", args.cache_dir])
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
