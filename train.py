"""One-command training pipeline.

Usage:
    python train.py            # full clean retrain (preprocess + train + ensemble)
    python train.py --skip-preprocess   # reuse existing split artifacts

Retrains from scratch: loads the dataset, cleans/encodes, splits, fits the
preprocessing pipeline on the training fold only, tunes + cross-validates all
models, trains the weighted soft-voting ensemble, and writes metrics.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="reuse existing data/split artifacts")
    parser.add_argument("--n-iter", type=int, default=8,
                        help="RandomizedSearchCV iterations per model")
    args = parser.parse_args()

    t0 = time.time()

    if not args.skip_preprocess:
        from src.data_preprocessing import run_preprocessing
        summary = run_preprocessing()
        print("[preprocess]", {k: v for k, v in summary.items()
                               if k != "selected_features"})

    from src.train_models import train_all
    metrics = train_all(n_iter=args.n_iter)

    print("\n===== TEST-SET RESULTS =====")
    for key, m in metrics["models"].items():
        t = m["test"]
        cv = m.get("cv", {}).get("accuracy", {})
        print(f"{m.get('name', key):28s} "
              f"acc={t['accuracy']:.4f} prec={t['precision_malignant']:.4f} "
              f"rec={t['recall_malignant']:.4f} f1={t['f1_malignant']:.4f} "
              f"auc={t['auc']:.4f} brier={t['brier_score']:.4f} "
              f"(cv acc {cv.get('mean', float('nan')):.4f}"
              f"±{cv.get('std', float('nan')):.4f})")

    print(f"\nDone in {time.time() - t0:.1f}s. Artefacts: models/, artifacts/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
