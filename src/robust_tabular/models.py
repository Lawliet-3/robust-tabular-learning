from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

SUPPORTED_MODELS: tuple[str, ...] = (
    "xgboost",
    "lightgbm",
    "catboost",
    "ft_transformer",
    "tabpfn",
    "hist_gradient_boosting",
)
PREPROCESSING_MODES: tuple[str, ...] = ("default", "native")


class ModelUnavailableError(ImportError):
    pass


def _columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numerical = [
        name
        for name in X.columns
        if pd.api.types.is_numeric_dtype(X[name]) and not pd.api.types.is_bool_dtype(X[name])
    ]
    categorical = [name for name in X.columns if name not in numerical]
    return numerical, categorical


def _normalize_missing(X: Any) -> Any:
    if not isinstance(X, pd.DataFrame):
        return X
    result: pd.DataFrame | None = None
    for column in X.columns:
        series = X[column]
        if isinstance(series.dtype, pd.CategoricalDtype):
            continue
        if pd.api.types.is_bool_dtype(series):
            if result is None:
                result = X.copy()
            result[column] = pd.Series(
                series.to_numpy(dtype=object, na_value=np.nan),
                index=X.index,
                dtype=object,
            )
        elif isinstance(series.dtype, pd.api.extensions.ExtensionDtype) and (
            pd.api.types.is_numeric_dtype(series)
        ):
            if result is None:
                result = X.copy()
            result[column] = pd.Series(
                series.to_numpy(dtype=np.float64, na_value=np.nan),
                index=X.index,
                dtype=np.float64,
            )
        elif isinstance(series.dtype, pd.api.extensions.ExtensionDtype) and (
            pd.api.types.is_string_dtype(series)
        ):
            if result is None:
                result = X.copy()
            result[column] = pd.Series(
                series.to_numpy(dtype=object, na_value=np.nan),
                index=X.index,
                dtype=object,
            )
    return X if result is None else result


class _NativePreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, categorical_mode: str = "category") -> None:
        self.categorical_mode = categorical_mode

    def fit(self, X: pd.DataFrame, y: Any = None) -> _NativePreprocessor:
        if self.categorical_mode not in {"category", "string"}:
            raise ValueError(f"Unsupported categorical_mode: {self.categorical_mode}")
        self.numerical_, self.categorical_ = _columns(X)
        self.columns_ = list(X.columns)
        if self.categorical_mode == "category":
            self.categories_: dict[str, list[str]] = {
                column: pd.Index(X[column].dropna().astype(str).unique()).tolist()
                for column in self.categorical_
            }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data: dict[str, Any] = {}
        for column in self.numerical_:
            data[column] = pd.to_numeric(X[column], errors="coerce").astype(np.float64)
        for column in self.categorical_:
            series = X[column]
            if self.categorical_mode == "category":
                values = series.astype(str).astype(object).where(series.notna(), np.nan)
                data[column] = pd.Categorical(values, categories=self.categories_[column])
            else:
                data[column] = series.astype(str).astype(object).where(
                    series.notna(), "__missing__"
                )
        return pd.DataFrame(data, index=X.index)[self.columns_]


def _preprocessor(X: pd.DataFrame, *, one_hot: bool) -> ColumnTransformer:
    numerical, categorical = _columns(X)
    numeric_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if not one_hot:
        numeric_steps.append(("scale", StandardScaler()))
    if one_hot:
        category_encoder: Any = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        )
    else:
        category_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float32
        )
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numerical),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                        ),
                        ("encode", category_encoder),
                    ]
                ),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )


def _optional_class(module: str, class_name: str) -> type:
    try:
        return getattr(importlib.import_module(module), class_name)
    except (ImportError, AttributeError) as exc:
        raise ModelUnavailableError(
            f"{class_name} is unavailable; install the corresponding optional dependency"
        ) from exc


def check_model_availability(models: Sequence[str]) -> dict[str, tuple[bool, str]]:
    status: dict[str, tuple[bool, str]] = {}
    module_checks = {
        "xgboost": ("xgboost", "XGBClassifier"),
        "lightgbm": ("lightgbm", "LGBMClassifier"),
        "catboost": ("catboost", "CatBoostClassifier"),
        "tabpfn": ("tabpfn", "TabPFNClassifier"),
    }
    for name in models:
        if name == "hist_gradient_boosting":
            status[name] = (True, "available")
        elif name == "ft_transformer":
            try:
                importlib.import_module("torch")
                importlib.import_module("robust_tabular._ft_transformer")
                status[name] = (True, "available")
            except ImportError:
                status[name] = (
                    False,
                    "FT-Transformer requires `pip install -e '.[neural]'`",
                )
        elif name in module_checks:
            module, class_name = module_checks[name]
            try:
                _optional_class(module, class_name)
                status[name] = (True, "available")
            except ModelUnavailableError as exc:
                status[name] = (False, str(exc))
        else:
            status[name] = (False, f"Unknown model: {name}")
    return status


def build_model(
    name: str,
    task: str,
    X: pd.DataFrame,
    seed: int,
    params: dict[str, Any] | None = None,
    preprocessing: str = "default",
) -> Pipeline:
    params = dict(params or {})
    if task not in {"classification", "regression"}:
        raise ValueError(f"Unsupported task: {task}")
    if preprocessing not in PREPROCESSING_MODES:
        raise ValueError(f"Unsupported preprocessing mode: {preprocessing}")

    numerical, categorical = _columns(X)
    if name == "xgboost":
        class_name = "XGBClassifier" if task == "classification" else "XGBRegressor"
        cls = _optional_class("xgboost", class_name)
        defaults: dict[str, Any] = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "n_jobs": 1,
            "random_state": seed,
        }
        if preprocessing == "native":
            defaults["enable_categorical"] = True
    elif name == "lightgbm":
        class_name = "LGBMClassifier" if task == "classification" else "LGBMRegressor"
        cls = _optional_class("lightgbm", class_name)
        defaults = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "n_jobs": 1,
            "random_state": seed,
            "verbosity": -1,
        }
    elif name == "catboost":
        class_name = "CatBoostClassifier" if task == "classification" else "CatBoostRegressor"
        cls = _optional_class("catboost", class_name)
        defaults = {
            "iterations": 300,
            "depth": 6,
            "learning_rate": 0.05,
            "thread_count": 1,
            "random_seed": seed,
            "verbose": False,
        }
        if preprocessing == "native" and categorical:
            defaults["cat_features"] = categorical
    elif name == "ft_transformer":
        cls = FTTransformerClassifier if task == "classification" else FTTransformerRegressor
        defaults = {"random_state": seed, "n_num_features": len(numerical)}
    elif name == "tabpfn":
        class_name = "TabPFNClassifier" if task == "classification" else "TabPFNRegressor"
        cls = _optional_class("tabpfn", class_name)
        defaults = {"random_state": seed}
    elif name == "hist_gradient_boosting":
        cls = (
            HistGradientBoostingClassifier
            if task == "classification"
            else HistGradientBoostingRegressor
        )
        defaults = {"max_iter": 150, "random_state": seed}
        if preprocessing == "native":
            defaults["categorical_features"] = "from_dtype"
    else:
        raise ValueError(f"Unknown model: {name}")

    defaults.update(params)
    estimator = cls(**defaults)

    if preprocessing == "native" and name != "ft_transformer":
        cat_mode = "string" if name == "catboost" else "category"
        preprocessor: Any = _NativePreprocessor(categorical_mode=cat_mode)
    else:
        preprocessor = _preprocessor(
            X, one_hot=name in {"xgboost", "lightgbm", "catboost"}
        )

    return Pipeline(
        [
            ("normalize", FunctionTransformer(_normalize_missing, validate=False)),
            ("preprocess", preprocessor),
            ("model", estimator),
        ]
    )


class _FTTransformerBase(BaseEstimator):
    def __init__(
        self,
        d_token: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        batch_size: int = 128,
        epochs: int = 30,
        weight_decay: float = 1e-5,
        random_state: int = 42,
        device: str = "auto",
        verbose: bool = False,
        n_num_features: int | None = None,
    ) -> None:
        self.d_token = d_token
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.random_state = random_state
        self.device = device
        self.verbose = verbose
        self.n_num_features = n_num_features

    def _fit_torch(
        self, X: np.ndarray, y: np.ndarray, classification: bool
    ) -> _FTTransformerBase:
        try:
            import torch
            from torch import nn
            from torch.utils.data import DataLoader, TensorDataset

            from ._ft_transformer import FTTransformerNet
        except ImportError as exc:
            raise ModelUnavailableError(
                "FT-Transformer requires `pip install -e '.[neural]'`"
            ) from exc
        if self.d_token % self.n_heads:
            raise ValueError("d_token must be divisible by n_heads")

        X_array = np.asarray(X, dtype=np.float32)
        if len(X_array) == 0 or X_array.ndim != 2 or X_array.shape[1] == 0:
            raise ValueError("Training features must be a non-empty 2D array")

        n_num = X_array.shape[1] if self.n_num_features is None else self.n_num_features
        if not 0 <= n_num <= X_array.shape[1]:
            raise ValueError("n_num_features must be between 0 and the number of feature columns")

        cat_cardinalities: list[int] = []
        for col in range(n_num, X_array.shape[1]):
            col_values = X_array[:, col]
            finite = col_values[np.isfinite(col_values)]
            max_code = int(np.floor(np.max(finite))) if finite.size else 0
            cat_cardinalities.append(max(0, max_code) + 2)

        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        device = "cuda" if self.device == "auto" and torch.cuda.is_available() else self.device
        if device == "auto":
            device = "cpu"

        y_array = np.asarray(y)
        self.classes_ = np.unique(y_array) if classification else None
        if classification:
            class_to_index = {value: index for index, value in enumerate(self.classes_)}
            y_array = np.asarray([class_to_index[value] for value in y_array], dtype=np.int64)
            output_dim = len(self.classes_)
            y_tensor = torch.tensor(y_array, dtype=torch.long)
        else:
            output_dim = 1
            self.y_mean_ = float(np.mean(y_array))
            self.y_scale_ = float(np.std(y_array)) or 1.0
            normalized_y = (y_array.astype(np.float32) - self.y_mean_) / self.y_scale_
            y_tensor = torch.tensor(normalized_y, dtype=torch.float32).reshape(-1, 1)

        self.model_ = FTTransformerNet(
            n_num_features=n_num,
            cat_cardinalities=cat_cardinalities,
            d_token=self.d_token,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            dropout=self.dropout,
            output_dim=output_dim,
        ).to(device)
        self.device_ = device

        loader = DataLoader(
            TensorDataset(torch.tensor(X_array), y_tensor),
            batch_size=max(1, min(self.batch_size, len(X_array))),
            shuffle=True,
            generator=torch.Generator().manual_seed(self.random_state),
        )
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_fn = nn.CrossEntropyLoss() if classification else nn.MSELoss()
        self.model_.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(self.model_(batch_X), batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=5.0)
                optimizer.step()
                total_loss += float(loss.detach()) * len(batch_X)
            if self.verbose:
                print(f"epoch={epoch + 1} loss={total_loss / len(X_array):.6f}")
        return self

    def _logits(self, X: np.ndarray) -> np.ndarray:
        import torch

        X_array = np.asarray(X, dtype=np.float32)
        if len(X_array) == 0:
            return np.empty((0, self.model_.head.out_features), dtype=np.float32)
        batch_size = max(self.batch_size, 256)
        self.model_.eval()
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(X_array), batch_size):
                tensor = torch.tensor(X_array[start : start + batch_size], device=self.device_)
                chunks.append(self.model_(tensor).cpu().numpy())
        return np.concatenate(chunks, axis=0)


class FTTransformerClassifier(_FTTransformerBase, ClassifierMixin):
    def fit(self, X: np.ndarray, y: np.ndarray) -> FTTransformerClassifier:
        return self._fit_torch(X, y, classification=True)  # type: ignore[return-value]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self._logits(X)
        shifted = logits - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class FTTransformerRegressor(_FTTransformerBase, RegressorMixin):
    def fit(self, X: np.ndarray, y: np.ndarray) -> FTTransformerRegressor:
        return self._fit_torch(X, y, classification=False)  # type: ignore[return-value]

    def predict(self, X: np.ndarray) -> np.ndarray:
        normalized = self._logits(X).reshape(-1)
        return normalized * self.y_scale_ + self.y_mean_
