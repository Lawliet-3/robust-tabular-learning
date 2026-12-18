from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .config import load_config
from .models import check_model_availability
from .report import create_markdown_report, create_plots
from .runner import _completed_keys, _load_checkpoint, expected_run_keys, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark robust tabular learning models")
    parser.add_argument("config", help="Path to a YAML benchmark configuration")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--restart",
        action="store_true",
        help="Ignore an existing checkpoint and start the configured run again",
    )
    mode.add_argument(
        "--retry-failed",
        action="store_true",
        help="Resume from checkpoint and retry previously failed or skipped runs",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Regenerate REPORT.md and figures from existing raw_results.csv without running fits",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration, check model availability, and report checkpoint progress",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.restart:
        config = replace(config, resume=False, retry_failed=False)
    elif args.retry_failed:
        config = replace(config, resume=True, retry_failed=True)

    output = Path(config.output_dir)
    checkpoint = output / "raw_results.csv"

    if args.dry_run:
        planned = expected_run_keys(config)
        expected_set = set(planned)
        records = _load_checkpoint(checkpoint)
        existing = pd.DataFrame.from_records(records)
        counts = (
            existing["status"].value_counts().to_dict()
            if not existing.empty and "status" in existing.columns
            else {}
        )
        if args.restart or not config.resume:
            done_count = 0
        elif config.retry_failed:
            ok_rows = (
                existing[existing["status"] == "ok"]
                if not existing.empty and "status" in existing.columns
                else existing.iloc[0:0]
            )
            done_count = len(_completed_keys(ok_rows) & expected_set)
        else:
            done_count = len(_completed_keys(existing) & expected_set)
        remaining = len(planned) - done_count
        print(
            f"Dry run for {args.config}: total={len(planned)} fits, "
            f"completed={done_count}, remaining={remaining}, output_dir={config.output_dir}"
        )
        if counts:
            print(f"Existing checkpoint status counts: {counts}")
        availability = check_model_availability(config.models)
        for model_name, (available, detail) in availability.items():
            state = "available" if available else f"unavailable ({detail})"
            print(f"  - {model_name}: {state}")
        return 0

    if args.report_only:
        if not checkpoint.exists():
            print(f"No results file found at {checkpoint}")
            return 1
        env_path = output / "environment.json"
        create_markdown_report(
            checkpoint,
            output / "REPORT.md",
            env_path if env_path.exists() else None,
        )
        plots = create_plots(checkpoint, output / "figures")
        print(
            f"Generated report at {output / 'REPORT.md'} and "
            f"{len(plots)} plot(s) in {output / 'figures'}"
        )
        return 0

    results = run_benchmark(config)
    counts = results["status"].value_counts().to_dict() if not results.empty else {}
    print(f"Completed {len(results)} runs: {counts}. Results: {config.output_dir}")
    return 1 if counts.get("failed", 0) else 0


if __name__ == "__main__":
    sys.exit(main())
