from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .models import PREPROCESSING_MODES, SUPPORTED_MODELS

MISSINGNESS_MECHANISMS: tuple[str, ...] = ("mcar", "mar", "mnar")


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    openml_id: int
    task: str
    target: str | None = None
    max_samples: int | None = None


@dataclass(frozen=True)
class BenchmarkConfig:
    seed: int = 42
    test_size: float = 0.2
    models: list[str] = field(default_factory=lambda: ["xgboost", "lightgbm", "catboost"])
    datasets: list[DatasetConfig] = field(default_factory=list)
    scenarios: list[str] = field(
        default_factory=lambda: ["standard", "low_data", "missingness", "covariate_shift"]
    )
    low_data_fractions: list[float] = field(default_factory=lambda: [0.1, 0.25, 0.5])
    missingness_rates: list[float] = field(default_factory=lambda: [0.1, 0.3, 0.5])
    repeats: int = 3
    output_dir: str = "results"
    model_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    resume: bool = True
    generate_report: bool = True
    retry_failed: bool = False
    missingness_mechanism: str = "mcar"
    preprocessing: str = "default"


def load_config(path: str | Path) -> BenchmarkConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    datasets = [DatasetConfig(**item) for item in raw.pop("datasets", [])]
    config = BenchmarkConfig(datasets=datasets, **raw)
    _validate(config)
    return config


def _validate(config: BenchmarkConfig) -> None:
    valid_tasks = {"classification", "regression"}
    valid_scenarios = {"standard", "low_data", "missingness", "covariate_shift"}
    if not config.datasets:
        raise ValueError("At least one dataset is required")
    if len({dataset.name for dataset in config.datasets}) != len(config.datasets):
        raise ValueError("Dataset names must be unique")
    if not config.models:
        raise ValueError("At least one model is required")
    unknown_models = set(config.models) - set(SUPPORTED_MODELS)
    if unknown_models:
        raise ValueError(f"Unknown models: {sorted(unknown_models)}")
    if not config.scenarios:
        raise ValueError("At least one scenario is required")
    unknown = set(config.scenarios) - valid_scenarios
    if unknown:
        raise ValueError(f"Unknown scenarios: {sorted(unknown)}")
    if config.missingness_mechanism not in MISSINGNESS_MECHANISMS:
        raise ValueError(f"Unknown missingness_mechanism: {config.missingness_mechanism}")
    if config.preprocessing not in PREPROCESSING_MODES:
        raise ValueError(f"Unknown preprocessing: {config.preprocessing}")
    if not 0 < config.test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if config.repeats < 1:
        raise ValueError("repeats must be at least 1")
    for dataset in config.datasets:
        if dataset.task not in valid_tasks:
            raise ValueError(f"Unsupported task for {dataset.name}: {dataset.task}")
        if dataset.max_samples is not None and dataset.max_samples < 5:
            raise ValueError(f"max_samples must be at least 5 for {dataset.name}")
    if "low_data" in config.scenarios and not config.low_data_fractions:
        raise ValueError("low_data_fractions must not be empty when low_data scenario is enabled")
    if "missingness" in config.scenarios and not config.missingness_rates:
        raise ValueError(
            "missingness_rates must not be empty when missingness scenario is enabled"
        )
    for value in [*config.low_data_fractions, *config.missingness_rates]:
        if not 0 < value < 1:
            raise ValueError("Scenario fractions and rates must be between 0 and 1")
