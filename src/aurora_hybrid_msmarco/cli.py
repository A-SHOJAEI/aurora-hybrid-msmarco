from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data_pipeline import run_data_pipeline
from .evaluation import run_evaluation
from .reporting import write_report_from_results
from .training import run_training


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AURORA hybrid retrieval pipeline")
    parser.add_argument("command", choices=["data", "train", "eval", "report"], help="Pipeline stage to run")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.command == "data":
        run_data_pipeline(
            config=cfg["data"],
            reproducibility=cfg["reproducibility"],
            paths=cfg["paths"],
        )
        return

    if args.command == "train":
        run_training(
            training_cfg=cfg["training"],
            fusion_cfg=cfg["fusion"],
            evaluation_cfg=cfg["evaluation"],
            reproducibility_cfg=cfg["reproducibility"],
            paths_cfg=cfg["paths"],
        )
        return

    if args.command == "eval":
        run_evaluation(
            training_cfg=cfg["training"],
            evaluation_cfg=cfg["evaluation"],
            paths_cfg=cfg["paths"],
        )
        return

    if args.command == "report":
        artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
        write_report_from_results(artifacts_dir / "results.json", artifacts_dir / "report.md")
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
