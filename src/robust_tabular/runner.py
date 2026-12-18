from __future__ import annotations

import importlib.util
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import BenchmarkConfig
from .data import (
    DatasetBundle,
    covariate_shift_split,
    inject_missingness,
    load_openml_dataset,
    low_data_subset,
    random_split,
)
from .metrics import evaluate
from .models import ModelUnavailableError, build_model
from .report import create_markdown_report, create_plots

RUN_KEY = [
    "dataset",
    "openml_id",
    "task",
    "model",
    "scenario",
    "severity",
    "repeat",
    "seed",
]
SUMMARY_EXCLUDED_NUMERIC = {"openml_id", "severity", "repeat", "seed"}
TRACKED_PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "catboost",
    "torch",
    "tabpfn",
]


def _sync_cuda() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _fit_model(
    bundle: DatasetBundle,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
    params: dict[str, Any],
    preprocessing: str = "default",
) -> tuple[Any, float, float]:
    model = build_model(
        model_name, bundle.task, X_train, seed, params, preprocessing=preprocessing
    )
    _sync_cuda()
    started = time.perf_counter()
    model.fit(X_train, y_train)
    _sync_cuda()
    fit_seconds = time.perf_counter() - started
    try:
        model_size_mb = len(pickle.dumps(model)) / (1024 * 1024)
    except (pickle.PickleError, TypeError, AttributeError):
        model_size_mb = float("nan")
    return model, fit_seconds, model_size_mb


def _evaluate_model(
    bundle: DatasetBundle,
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    fit_seconds: float,
    model_size_mb: float,
) -> dict[str, Any]:
    score: np.ndarray | None = None
    if (
        bundle.task == "classification"
        and hasattr(model, "predict_proba")
        and hasattr(model, "classes_")
    ):
        _sync_cuda()
        started = time.perf_counter()
        score = np.asarray(model.predict_proba(X_test))
        _sync_cuda()
        predict_seconds = time.perf_counter() - started
        classes = np.asarray(model.classes_)
        prediction = classes[np.argmax(score, axis=1)]
    else:
        _sync_cuda()
        started = time.perf_counter()
        prediction = np.asarray(model.predict(X_test))
        _sync_cuda()
        predict_seconds = time.perf_counter() - started
    labels = getattr(model, "classes_", None)
    metrics = evaluate(bundle.task, y_test.to_numpy(), prediction, score, labels=labels)
    return {
        **metrics,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "latency_ms_per_1000": predict_seconds * 1_000_000 / max(1, len(X_test)),
        "model_size_mb": model_size_mb,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": X_train.shape[1],
    }


def _scenario_cases(
    bundle: DatasetBundle,
    config: BenchmarkConfig,
    repeat_seed: int,
):
    X_train, X_test, y_train, y_test = random_split(
        bundle.X, bundle.y, bundle.task, config.test_size, repeat_seed
    )
    if "standard" in config.scenarios:
        yield "standard", 0.0, X_train, X_test, y_train, y_test
    if "low_data" in config.scenarios:
        for fraction in config.low_data_fractions:
            small_X, small_y = low_data_subset(
                X_train, y_train, fraction, bundle.task, repeat_seed
            )
            yield "low_data", fraction, small_X, X_test, small_y, y_test
    if "missingness" in config.scenarios:
        for rate in config.missingness_rates:
            corrupted = inject_missingness(
                X_test,
                rate,
                repeat_seed + int(rate * 1000),
                mechanism=config.missingness_mechanism,
            )
            yield "missingness", rate, X_train, corrupted, y_train, y_test
    if "covariate_shift" in config.scenarios:
        shift = covariate_shift_split(
            bundle.X, bundle.y, config.test_size, repeat_seed
        )
        yield "covariate_shift", config.test_size, *shift


def _normalize_key(raw: tuple[Any, ...]) -> tuple[Any, ...]:
    dataset, openml_id, task, model, scenario, severity, repeat, seed = raw
    return (
        str(dataset),
        int(openml_id),
        str(task),
        str(model),
        str(scenario),
        round(float(severity), 6),
        int(repeat),
        int(seed),
    )


def _scenario_severities(config: BenchmarkConfig) -> list[tuple[str, float]]:
    pairs: list[tuple[str, float]] = []
    if "standard" in config.scenarios:
        pairs.append(("standard", 0.0))
    if "low_data" in config.scenarios:
        pairs.extend(("low_data", float(fraction)) for fraction in config.low_data_fractions)
    if "missingness" in config.scenarios:
        pairs.extend(("missingness", float(rate)) for rate in config.missingness_rates)
    if "covariate_shift" in config.scenarios:
        pairs.append(("covariate_shift", float(config.test_size)))
    return pairs


def expected_run_keys(config: BenchmarkConfig) -> list[tuple[Any, ...]]:
    severities = _scenario_severities(config)
    keys: list[tuple[Any, ...]] = []
    for dataset_config in config.datasets:
        for repeat in range(config.repeats):
            repeat_seed = config.seed + repeat
            for scenario, severity in severities:
                for model_name in config.models:
                    keys.append(
                        _normalize_key(
                            (
                                dataset_config.name,
                                dataset_config.openml_id,
                                dataset_config.task,
                                model_name,
                                scenario,
                                severity,
                                repeat,
                                repeat_seed,
                            )
                        )
                    )
    return keys


def _add_degradation(results: pd.DataFrame) -> pd.DataFrame:
    results = results.copy()
    if results.empty or "status" not in results:
        return results
    results["primary_metric"] = np.where(results["task"] == "classification", "f1_macro", "rmse")
    results["performance_degradation"] = np.nan
    results["relative_performance_degradation"] = np.nan
    has_log_loss = "log_loss" in results.columns
    if has_log_loss:
        results["log_loss_degradation"] = np.nan
    successful = results[results["status"] == "ok"]
    if successful.empty:
        return results
    keys = ["dataset", "model", "repeat"]
    standards = (
        successful[successful["scenario"] == "standard"]
        .drop_duplicates(subset=keys, keep="last")
        .set_index(keys)
    )
    for index, row in successful.iterrows():
        key = (row["dataset"], row["model"], row["repeat"])
        if key not in standards.index:
            continue
        metric = row["primary_metric"]
        if metric not in standards.columns:
            continue
        baseline = standards.loc[key, metric]
        value = row.get(metric, np.nan)
        if pd.notna(value) and pd.notna(baseline):
            degradation = baseline - value if metric == "f1_macro" else value - baseline
            results.loc[index, "performance_degradation"] = degradation
            if baseline != 0:
                results.loc[index, "relative_performance_degradation"] = degradation / abs(baseline)
        if (
            has_log_loss
            and "log_loss" in standards.columns
            and row["task"] == "classification"
        ):
            baseline_ll = standards.loc[key, "log_loss"]
            value_ll = row.get("log_loss", np.nan)
            if pd.notna(baseline_ll) and pd.notna(value_ll):
                results.loc[index, "log_loss_degradation"] = float(value_ll) - float(baseline_ll)
    return results


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _write_outputs(results: pd.DataFrame, output: Path) -> pd.DataFrame:
    enriched = _add_degradation(results)
    _atomic_csv(enriched, output / "raw_results.csv")
    if not enriched.empty and "status" in enriched.columns:
        ok = enriched[enriched["status"] == "ok"]
        group_cols = ["dataset", "task", "model", "scenario", "severity"]
        numeric = [
            column
            for column in ok.select_dtypes(include="number").columns
            if column not in SUMMARY_EXCLUDED_NUMERIC
        ]
        if not ok.empty and numeric:
            grouped = ok.groupby(group_cols, dropna=False)
            counts = grouped.size().rename("n_runs").reset_index()
            summary = grouped[numeric].agg(["mean", "std"])
            summary.columns = ["_".join(column).rstrip("_") for column in summary.columns]
            summary_df = counts.merge(summary.reset_index(), on=group_cols, how="left")
            _atomic_csv(summary_df, output / "summary.csv")
        elif not ok.empty:
            counts = ok.groupby(group_cols, dropna=False).size().rename("n_runs").reset_index()
            _atomic_csv(counts, output / "summary.csv")
    return enriched


def _package_versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for package in TRACKED_PACKAGES:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def _git_commit() -> str | None:
    if commit := os.environ.get("GITHUB_SHA"):
        return commit
    repo_dir = Path(__file__).resolve().parent
    for cwd in (repo_dir, None):
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=cwd,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if commit_sha := completed.stdout.strip():
                return commit_sha
        except (FileNotFoundError, subprocess.SubprocessError):
            continue
    return None


def _gpu_info() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"cuda_available": False, "gpu_name": None}
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
        return {"cuda_available": cuda_available, "gpu_name": gpu_name}
    except Exception:
        return {"cuda_available": False, "gpu_name": None}


def _write_provenance(config: BenchmarkConfig, output: Path) -> None:
    (output / "run_config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    environment = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "gpu": _gpu_info(),
        "missingness_mechanism": config.missingness_mechanism,
        "preprocessing": config.preprocessing,
        "packages": _package_versions(),
    }
    (output / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )


def _experiment_config(config: BenchmarkConfig) -> dict[str, Any]:
    comparable = asdict(config)
    comparable.pop("resume", None)
    comparable.pop("generate_report", None)
    comparable.pop("retry_failed", None)
    return comparable


def _validate_resume_config(config: BenchmarkConfig, output: Path) -> None:
    path = output / "run_config.json"
    if not path.exists():
        return
    previous = json.loads(path.read_text(encoding="utf-8"))
    previous.pop("resume", None)
    previous.pop("generate_report", None)
    previous.pop("retry_failed", None)
    previous.setdefault("missingness_mechanism", "mcar")
    previous.setdefault("preprocessing", "default")
    if previous != _experiment_config(config):
        raise ValueError(
            "The checkpoint was created with a different configuration; "
            "use --restart or choose another output_dir"
        )


def _load_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        existing = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return []
    if existing.empty:
        return []
    if "error" in existing.columns:
        existing["error"] = existing["error"].fillna("")
    return existing.to_dict(orient="records")


def _completed_keys(results: pd.DataFrame) -> set[tuple[Any, ...]]:
    if results.empty or not set(RUN_KEY).issubset(results.columns):
        return set()
    return {_normalize_key(row) for row in results[RUN_KEY].itertuples(index=False, name=None)}


def run_benchmark(config: BenchmarkConfig) -> pd.DataFrame:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "raw_results.csv"
    if config.resume and checkpoint.exists():
        _validate_resume_config(config, output)
        records = _load_checkpoint(checkpoint)
        if config.retry_failed:
            records = [row for row in records if row.get("status") == "ok"]
    else:
        if checkpoint.exists():
            checkpoint.unlink()
        records = []
    completed = _completed_keys(pd.DataFrame.from_records(records))
    _write_provenance(config, output)

    severities = _scenario_severities(config)
    for dataset_config in config.datasets:
        dataset_keys = [
            _normalize_key(
                (
                    dataset_config.name,
                    dataset_config.openml_id,
                    dataset_config.task,
                    model_name,
                    scenario,
                    severity,
                    repeat,
                    config.seed + repeat,
                )
            )
            for repeat in range(config.repeats)
            for scenario, severity in severities
            for model_name in config.models
        ]
        if all(key in completed for key in dataset_keys):
            continue
        bundle = load_openml_dataset(dataset_config, config.seed)
        for repeat in range(config.repeats):
            repeat_seed = config.seed + repeat
            repeat_keys = [
                _normalize_key(
                    (
                        bundle.name,
                        dataset_config.openml_id,
                        bundle.task,
                        model_name,
                        scenario,
                        severity,
                        repeat,
                        repeat_seed,
                    )
                )
                for scenario, severity in severities
                for model_name in config.models
            ]
            if all(key in completed for key in repeat_keys):
                continue
            cases = list(_scenario_cases(bundle, config, repeat_seed))
            fit_kwargs = (
                {"preprocessing": config.preprocessing}
                if config.preprocessing != "default"
                else {}
            )
            for model_name in config.models:
                clean_fit: tuple[Any, float, float] | None = None
                model_params = config.model_params.get(model_name, {})
                for scenario, severity, X_train, X_test, y_train, y_test in cases:
                    base = {
                        "dataset": bundle.name,
                        "openml_id": dataset_config.openml_id,
                        "task": bundle.task,
                        "model": model_name,
                        "scenario": scenario,
                        "severity": severity,
                        "repeat": repeat,
                        "seed": repeat_seed,
                    }
                    key = _normalize_key(tuple(base[column] for column in RUN_KEY))
                    if key in completed:
                        continue
                    try:
                        if scenario in {"standard", "missingness"}:
                            if clean_fit is None:
                                clean_fit = _fit_model(
                                    bundle,
                                    model_name,
                                    X_train,
                                    y_train,
                                    repeat_seed,
                                    model_params,
                                    **fit_kwargs,
                                )
                            fitted_model, fit_seconds, model_size_mb = clean_fit
                        else:
                            fitted_model, fit_seconds, model_size_mb = _fit_model(
                                bundle,
                                model_name,
                                X_train,
                                y_train,
                                repeat_seed,
                                model_params,
                                **fit_kwargs,
                            )
                        measured = _evaluate_model(
                            bundle,
                            fitted_model,
                            X_train,
                            X_test,
                            y_test,
                            fit_seconds,
                            model_size_mb,
                        )
                        records.append({**base, "status": "ok", "error": "", **measured})
                    except ModelUnavailableError as exc:
                        records.append({**base, "status": "skipped", "error": str(exc)})
                    except Exception as exc:  # isolate failed model/dataset combinations
                        records.append(
                            {**base, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                        )
                    completed.add(key)
                    _write_outputs(pd.DataFrame.from_records(records), output)
                    print(
                        f"checkpointed dataset={bundle.name} model={model_name} "
                        f"scenario={scenario} severity={severity} repeat={repeat}"
                    )
                clean_fit = None

    results = _write_outputs(pd.DataFrame.from_records(records), output)
    if config.generate_report:
        create_markdown_report(checkpoint, output / "REPORT.md", output / "environment.json")
        create_plots(checkpoint, output / "figures")
    return results
