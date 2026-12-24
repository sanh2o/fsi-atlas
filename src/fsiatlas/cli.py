"""CLI entry point for running the full FSIAtlas pipeline."""

from __future__ import annotations

import argparse

from fsiatlas.features import build_features
from fsiatlas.fsi import run_fsi_analysis
from fsiatlas.ingest import main as ingest_main
from fsiatlas.models import main as models_main
from fsiatlas.occupancy import compute_occupancy
from fsiatlas.report import generate_report
from fsiatlas.viz import build_all_viz


def main() -> None:
    parser = argparse.ArgumentParser(description="FSIAtlas — Greater Mumbai Building & DCPR 2034 FSI pipeline")
    parser.add_argument(
        "step",
        choices=["ingest", "features", "models", "occupancy", "fsi", "viz", "report", "run-all"],
        default="run-all",
        nargs="?",
    )
    args = parser.parse_args()
    if args.step in ("ingest", "run-all"):
        ingest_main()
    if args.step in ("features", "run-all"):
        build_features()
    if args.step in ("models", "run-all"):
        models_main()
    if args.step in ("occupancy", "run-all"):
        compute_occupancy()
    if args.step in ("fsi", "run-all"):
        run_fsi_analysis()
    if args.step in ("viz", "run-all"):
        build_all_viz()
    if args.step in ("report", "run-all"):
        generate_report()


if __name__ == "__main__":
    main()

