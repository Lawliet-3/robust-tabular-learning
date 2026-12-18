from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _read_results(results_path: str | Path) -> pd.DataFrame:
    path = Path(results_path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]

    def cell(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def _format_mean_std(mean: float, std: float) -> str:
    if pd.isna(mean):
        return ""
    if pd.notna(std):
        return f"{mean:.4f} ± {std:.4f}"
    return f"{mean:.4f}"


def _standard_task_table(
    frame: pd.DataFrame,
    primary_metric: str,
    secondary_metrics: list[str],
    ascending: bool,
) -> pd.DataFrame:
    metrics = [
        metric
        for metric in [primary_metric, *secondary_metrics]
        if metric in frame.columns and frame[metric].notna().any()
    ]
    grouped = frame.groupby(["dataset", "model"])[metrics].agg(["mean", "std"]).reset_index()
    grouped = grouped.sort_values(
        by=[("dataset", ""), (primary_metric, "mean")],
        ascending=[True, ascending],
    )
    table = pd.DataFrame(
        {
            "dataset": grouped[("dataset", "")].to_numpy(),
            "model": grouped[("model", "")].to_numpy(),
        }
    )
    for metric in metrics:
        means = grouped[(metric, "mean")]
        stds = grouped[(metric, "std")]
        table[metric] = [_format_mean_std(m, s) for m, s in zip(means, stds, strict=True)]
    return table


def _model_rankings_table(ok: pd.DataFrame) -> pd.DataFrame | None:
    if "dataset" not in ok.columns or "model" not in ok.columns:
        return None
    standard = ok[ok["scenario"] == "standard"]
    if standard.empty or standard["model"].nunique() < 2:
        return None

    clean_records: list[dict[str, Any]] = []
    for (dataset, task), group in standard.groupby(["dataset", "task"], dropna=False):
        metric = "f1_macro" if task == "classification" else "rmse"
        ascending = task != "classification"
        if metric not in group.columns:
            continue
        means = group.groupby("model")[metric].mean().dropna()
        if len(means) < 2:
            continue
        ranks = means.rank(ascending=ascending, method="average")
        for model_name, rank_val in ranks.items():
            clean_records.append(
                {
                    "model": model_name,
                    "dataset": dataset,
                    "rank": float(rank_val),
                    "win": int(rank_val == 1.0),
                }
            )
    if not clean_records:
        return None

    clean_df = pd.DataFrame(clean_records)
    summary = (
        clean_df.groupby("model", as_index=False)
        .agg(
            **{
                "clean mean rank": ("rank", "mean"),
                "clean #1 wins": ("win", "sum"),
                "datasets": ("dataset", "nunique"),
            }
        )
    )
    summary["clean #1 wins"] = summary["clean #1 wins"].astype(int)
    summary["datasets"] = summary["datasets"].astype(int)

    robust = ok[
        (ok["scenario"] != "standard")
        & ("relative_performance_degradation" in ok.columns)
    ]
    if (
        not robust.empty
        and "relative_performance_degradation" in robust.columns
        and robust["relative_performance_degradation"].notna().any()
    ):
        cond_cols = (
            ["dataset", "scenario", "severity"]
            if "severity" in robust.columns and robust["severity"].notna().any()
            else ["dataset", "scenario"]
        )
        robust_records: list[dict[str, Any]] = []
        for _, group in robust.groupby(cond_cols, dropna=False):
            means = group.groupby("model")["relative_performance_degradation"].mean().dropna()
            if len(means) < 2:
                continue
            ranks = means.rank(ascending=True, method="average")
            for model_name, rank_val in ranks.items():
                robust_records.append({"model": model_name, "robust_rank": float(rank_val)})
        if robust_records:
            rob_df = (
                pd.DataFrame(robust_records)
                .groupby("model", as_index=False)["robust_rank"]
                .mean()
                .rename(columns={"robust_rank": "robustness mean rank"})
            )
            summary = summary.merge(rob_df, on="model", how="left")

    return summary.sort_values(["clean mean rank", "model"], ascending=[True, True])


def _calibration_table(ok: pd.DataFrame) -> pd.DataFrame | None:
    if "task" not in ok.columns or "scenario" not in ok.columns or "model" not in ok.columns:
        return None
    cls_ok = ok[ok["task"] == "classification"].copy()
    if cls_ok.empty:
        return None
    if (
        "log_loss_degradation" not in cls_ok.columns
        or not cls_ok.loc[cls_ok["scenario"] != "standard", "log_loss_degradation"].notna().any()
    ):
        if "log_loss" not in cls_ok.columns:
            return None
        key_cols = [col for col in ["dataset", "model", "repeat"] if col in cls_ok.columns]
        if not key_cols:
            return None
        std = (
            cls_ok[cls_ok["scenario"] == "standard"]
            .drop_duplicates(subset=key_cols, keep="last")
            .set_index(key_cols)["log_loss"]
        )
        if std.dropna().empty:
            return None
        cls_ok["log_loss_degradation"] = np.nan
        for idx, row in cls_ok.iterrows():
            key = tuple(row[col] for col in key_cols) if len(key_cols) > 1 else row[key_cols[0]]
            if key in std.index and pd.notna(std.loc[key]) and pd.notna(row["log_loss"]):
                cls_ok.loc[idx, "log_loss_degradation"] = float(row["log_loss"]) - float(
                    std.loc[key]
                )

    cal = cls_ok[
        (cls_ok["scenario"] != "standard") & cls_ok["log_loss_degradation"].notna()
    ]
    if cal.empty:
        return None
    has_severity = "severity" in cal.columns and cal["severity"].notna().any()
    group_cols = ["model", "scenario", "severity"] if has_severity else ["model", "scenario"]
    table = (
        cal.groupby(group_cols, dropna=False)["log_loss_degradation"]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    table["count"] = table["count"].astype(int)
    table = table.rename(
        columns={"count": "n", "mean": "mean delta log_loss", "std": "std"}
    )
    sort_cols = (
        ["scenario", "severity", "mean delta log_loss"]
        if has_severity
        else ["scenario", "mean delta log_loss"]
    )
    return table.sort_values(sort_cols)


def _environment_lines(environment_path: str | Path | None) -> list[str]:
    if not environment_path or not Path(environment_path).exists():
        return []
    environment: dict[str, Any] = json.loads(Path(environment_path).read_text(encoding="utf-8"))
    lines = [
        "## Environment",
        "",
        f"- Git commit: `{environment.get('git_commit') or 'unavailable'}`",
        f"- Platform: `{environment.get('platform') or 'unavailable'}`",
        f"- Python: `{str(environment.get('python', 'unavailable')).splitlines()[0]}`",
    ]
    gpu = environment.get("gpu")
    if isinstance(gpu, dict):
        if gpu.get("cuda_available") and gpu.get("gpu_name"):
            lines.append(f"- GPU: `{gpu['gpu_name']}`")
        else:
            lines.append("- GPU: `CPU only`")
    if environment.get("missingness_mechanism"):
        lines.append(f"- Missingness mechanism: `{environment['missingness_mechanism']}`")
    if environment.get("preprocessing"):
        lines.append(f"- Preprocessing: `{environment['preprocessing']}`")
    packages = environment.get("packages")
    if isinstance(packages, dict):
        installed = [f"{name}={ver}" for name, ver in packages.items() if ver]
        if installed:
            lines.append(f"- Packages: `{', '.join(installed)}`")
    lines.append("")
    return lines


def create_markdown_report(
    results_path: str | Path,
    output_path: str | Path,
    environment_path: str | Path | None = None,
) -> None:
    results = _read_results(results_path)
    if results.empty or "status" not in results.columns:
        lines = [
            "# Robust Tabular Learning — Benchmark Report",
            "",
            f"Successful runs: **0** of **{len(results)}**.",
            "",
            *_environment_lines(environment_path),
        ]
        Path(output_path).write_text("\n".join(lines), encoding="utf-8")
        return

    ok = results[results["status"] == "ok"].copy()
    lines = ["# Robust Tabular Learning — Benchmark Report", ""]
    lines.extend(
        [
            f"Successful runs: **{len(ok)}** of **{len(results)}**.",
            "Values aggregate all completed seeds and are shown as mean ± standard deviation.",
            "",
        ]
    )
    if not ok.empty and "task" in ok.columns and "scenario" in ok.columns:
        for task, metric, secondary, ascending in [
            ("classification", "f1_macro", ["accuracy", "roc_auc", "log_loss"], False),
            ("regression", "rmse", ["mae", "r2"], True),
        ]:
            subset = ok[(ok["task"] == task) & (ok["scenario"] == "standard")]
            if subset.empty or metric not in subset or not subset[metric].notna().any():
                continue
            table = _standard_task_table(subset, metric, secondary, ascending)
            lines.extend([f"## Standard {task}", "", _markdown_table(table), ""])

        rankings = _model_rankings_table(ok)
        if rankings is not None:
            lines.extend(["## Model rankings", "", _markdown_table(rankings), ""])

        robust = ok[ok["scenario"] != "standard"]
        if (
            not robust.empty
            and "relative_performance_degradation" in robust
            and robust["relative_performance_degradation"].notna().any()
        ):
            has_severity = "severity" in robust.columns and robust["severity"].notna().any()
            group_cols = (
                ["model", "scenario", "severity"] if has_severity else ["model", "scenario"]
            )
            table = (
                robust.groupby(group_cols, dropna=False)["relative_performance_degradation"]
                .agg(["count", "mean", "std"])
                .reset_index()
            )
            table["count"] = table["count"].astype(int)
            table["mean"] *= 100
            table["std"] *= 100
            table["95% CI (±%)"] = np.where(
                (table["count"] >= 2) & table["std"].notna(),
                1.96 * table["std"] / np.sqrt(table["count"]),
                np.nan,
            )
            sort_cols = (
                ["scenario", "severity", "mean degradation (%)"]
                if has_severity
                else ["scenario", "mean degradation (%)"]
            )
            table = table.rename(
                columns={
                    "count": "n",
                    "mean": "mean degradation (%)",
                    "std": "std (%)",
                }
            )
            table = table[
                [*group_cols, "n", "mean degradation (%)", "std (%)", "95% CI (±%)"]
            ].sort_values(sort_cols)
            lines.extend(["## Relative robustness degradation", "", _markdown_table(table), ""])

        calibration = _calibration_table(ok)
        if calibration is not None:
            lines.extend(
                ["## Calibration degradation (log loss)", "", _markdown_table(calibration), ""]
            )

    efficiency_cols = [
        column
        for column in ["fit_seconds", "predict_seconds", "latency_ms_per_1000", "model_size_mb"]
        if column in ok.columns and ok[column].notna().any()
    ]
    if not ok.empty and efficiency_cols and "model" in ok.columns:
        efficiency = ok.groupby("model", as_index=False)[efficiency_cols].mean()
        if "fit_seconds" in efficiency.columns:
            efficiency = efficiency.sort_values("fit_seconds", ascending=True)
        lines.extend(["## Efficiency", "", _markdown_table(efficiency), ""])

    failures = results[results["status"] != "ok"]
    if not failures.empty:
        failure_cols = [
            column
            for column in ["model", "dataset", "status", "error"]
            if column in failures.columns
        ]
        if failure_cols:
            lines.extend(
                [
                    "## Skipped or failed runs",
                    "",
                    _markdown_table(failures[failure_cols].drop_duplicates()),
                    "",
                ]
            )

    lines.extend(_environment_lines(environment_path))
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def _task_axes(plt: Any, tasks: list[str], title: str) -> tuple[Any, list[Any]]:
    figure, axes = plt.subplots(1, len(tasks), figsize=(7 * len(tasks), 5), squeeze=False)
    figure.suptitle(title)
    return figure, list(axes[0])


def create_plots(results_path: str | Path, output_dir: str | Path) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    results = _read_results(results_path)
    if results.empty or not {"status", "task"}.issubset(results.columns):
        return []
    ok = results[results["status"] == "ok"].copy()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    tasks = [task for task in ["classification", "regression"] if task in set(ok["task"])]
    if not tasks:
        return created

    standard = ok[ok["scenario"] == "standard"] if "scenario" in ok.columns else ok.iloc[0:0]
    standard_tasks = [
        task
        for task in tasks
        if not standard[standard["task"] == task].empty
        and ("f1_macro" if task == "classification" else "rmse") in standard.columns
    ]
    if standard_tasks:
        figure, axes = _task_axes(plt, standard_tasks, "Clean performance")
        try:
            plotted = False
            for axis, task in zip(axes, standard_tasks, strict=True):
                metric = "f1_macro" if task == "classification" else "rmse"
                pivot = standard[standard["task"] == task].pivot_table(
                    index="dataset", columns="model", values=metric, aggfunc="mean"
                )
                if pivot.empty:
                    continue
                pivot.plot(kind="bar", ax=axis)
                label = (
                    "Macro-F1 (higher is better)"
                    if task == "classification"
                    else "RMSE (lower is better)"
                )
                axis.set_ylabel(label)
                axis.set_xlabel("")
                axis.tick_params(axis="x", rotation=20)
                plotted = True
            if plotted:
                figure.tight_layout()
                path = output / "clean_performance.png"
                figure.savefig(path, dpi=160, bbox_inches="tight")
                created.append(path)
        finally:
            plt.close(figure)

    robust = ok[ok["scenario"] != "standard"].copy() if "scenario" in ok.columns else ok.iloc[0:0]
    has_degradation = (
        not robust.empty
        and "relative_performance_degradation" in robust.columns
        and robust["relative_performance_degradation"].notna().any()
    )
    has_multi_severity = (
        has_degradation
        and "severity" in robust.columns
        and robust["severity"].notna().any()
        and (robust.groupby("scenario")["severity"].nunique() > 1).any()
    )
    if has_degradation:
        if has_multi_severity:
            robust["condition"] = robust.apply(
                lambda row: f"{row['scenario']} ({float(row['severity']):g})"
                if pd.notna(row["severity"])
                else str(row["scenario"]),
                axis=1,
            )
            index_col = "condition"
        else:
            index_col = "scenario"
        pivot = (
            robust.pivot_table(
                index=index_col,
                columns="model",
                values="relative_performance_degradation",
                aggfunc="mean",
            )
            * 100
        )
        if not pivot.empty:
            axis = pivot.plot(kind="bar", figsize=(10, 5), title="Relative robustness degradation")
            figure = axis.get_figure()
            try:
                axis.axhline(0, color="black", linewidth=0.8)
                axis.set_ylabel("Primary-metric degradation (%)")
                axis.set_xlabel("")
                axis.tick_params(axis="x", rotation=20)
                figure.tight_layout()
                path = output / "robustness_degradation.png"
                figure.savefig(path, dpi=160, bbox_inches="tight")
                created.append(path)
            finally:
                plt.close(figure)

    cost_data: list[tuple[str, str, pd.DataFrame]] = []
    for task in tasks:
        metric = "f1_macro" if task == "classification" else "rmse"
        subset = standard[standard["task"] == task]
        if subset.empty or "fit_seconds" not in subset.columns or metric not in subset.columns:
            continue
        grouped = subset.groupby("model", as_index=False)[["fit_seconds", metric]].mean()
        grouped = grouped[(grouped["fit_seconds"] > 0) & grouped[metric].notna()]
        if not grouped.empty:
            cost_data.append((task, metric, grouped))
    if cost_data:
        figure, axes = _task_axes(
            plt, [item[0] for item in cost_data], "Predictive quality versus fit cost"
        )
        try:
            for axis, (task, metric, grouped) in zip(axes, cost_data, strict=True):
                axis.scatter(grouped["fit_seconds"], grouped[metric])
                for row in grouped.itertuples(index=False):
                    axis.annotate(row.model, (row.fit_seconds, getattr(row, metric)), fontsize=8)
                axis.set_xscale("log")
                axis.set_xlabel("Mean fit time (seconds, log scale)")
                axis.set_ylabel("Macro-F1" if task == "classification" else "RMSE")
                axis.grid(alpha=0.25)
            figure.tight_layout()
            path = output / "quality_vs_cost.png"
            figure.savefig(path, dpi=160, bbox_inches="tight")
            created.append(path)
        finally:
            plt.close(figure)

    if has_multi_severity:
        multi_scenarios = [
            scenario
            for scenario, count in robust.groupby("scenario")["severity"].nunique().items()
            if count > 1
        ]
        if multi_scenarios:
            figure, axes = plt.subplots(
                1,
                len(multi_scenarios),
                figsize=(7 * len(multi_scenarios), 5),
                squeeze=False,
            )
            figure.suptitle("Robustness degradation across severities")
            try:
                for axis, scenario in zip(list(axes[0]), multi_scenarios, strict=True):
                    sub = robust[robust["scenario"] == scenario]
                    curve = (
                        sub.groupby(["severity", "model"])["relative_performance_degradation"]
                        .mean()
                        .unstack("model")
                        * 100
                    )
                    curve = curve.sort_index()
                    for model_name in curve.columns:
                        series = curve[model_name].dropna()
                        if not series.empty:
                            axis.plot(series.index, series.values, marker="o", label=model_name)
                    axis.axhline(0, color="black", linewidth=0.8, linestyle="--")
                    axis.set_title(str(scenario))
                    axis.set_xlabel("Severity")
                    axis.set_ylabel("Primary-metric degradation (%)")
                    axis.grid(alpha=0.25)
                    axis.legend()
                figure.tight_layout()
                path = output / "severity_curves.png"
                figure.savefig(path, dpi=160, bbox_inches="tight")
                created.append(path)
            finally:
                plt.close(figure)

    return created
