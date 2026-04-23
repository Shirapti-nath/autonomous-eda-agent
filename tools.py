"""EDA tool functions — pure pandas/numpy, no LLM calls."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import CLASSIFICATION_THRESHOLD, CORRELATION_FIGSIZE, PLOT_DPI, PLOT_FIGSIZE

warnings.filterwarnings("ignore")


# ── 1. Load ──────────────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load CSV, JSON, or Excel file into a DataFrame and print basic info."""
    p = Path(path)
    ext = p.suffix.lower()
    loaders = {
        ".csv": pd.read_csv,
        ".json": pd.read_json,
        ".xlsx": pd.read_excel,
        ".xls": pd.read_excel,
    }
    if ext not in loaders:
        raise ValueError(f"Unsupported file type: {ext}")
    df = loaders[ext](path)
    print(f"  Loaded '{p.name}' — shape: {df.shape}, columns: {list(df.columns)}")
    print(f"  dtypes:\n{df.dtypes.to_string()}")
    return df


# ── 2. Describe ───────────────────────────────────────────────────────────────

def describe_dataset(df: pd.DataFrame) -> dict:
    """Return high-level metadata: shape, column names, dtypes, memory usage."""
    return {
        "shape": df.shape,
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "memory_usage_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
        "numeric_cols": list(df.select_dtypes(include="number").columns),
        "categorical_cols": list(df.select_dtypes(exclude="number").columns),
    }


# ── 3. Missing values ─────────────────────────────────────────────────────────

def detect_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing value counts, percentages, and fill suggestions."""
    missing = df.isnull().sum()
    pct = (missing / len(df) * 100).round(2)
    suggestions = []
    for col in df.columns:
        if missing[col] == 0:
            suggestions.append("none")
        elif df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            suggestions.append("median" if pct[col] < 20 else "drop column")
        else:
            suggestions.append("mode" if pct[col] < 20 else "drop column")
    return pd.DataFrame({
        "missing_count": missing,
        "missing_pct": pct,
        "fill_suggestion": suggestions,
    })


# ── 4. Outliers ───────────────────────────────────────────────────────────────

def detect_outliers(df: pd.DataFrame) -> dict:
    """Detect outliers in numeric columns using the IQR method."""
    result: dict[str, dict] = {}
    numeric = df.select_dtypes(include="number")
    for col in numeric.columns:
        q1 = numeric[col].quantile(0.25)
        q3 = numeric[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (numeric[col] < lower) | (numeric[col] > upper)
        result[col] = {
            "outlier_count": int(outlier_mask.sum()),
            "outlier_pct": round(outlier_mask.mean() * 100, 2),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
        }
    return result


# ── 5. Descriptive stats ──────────────────────────────────────────────────────

def compute_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute extended descriptive statistics including skewness and kurtosis."""
    numeric = df.select_dtypes(include="number")
    stats = numeric.describe().T
    stats["median"] = numeric.median()
    stats["skewness"] = numeric.skew()
    stats["kurtosis"] = numeric.kurtosis()
    return stats.round(4)


# ── 6. Distribution plots ─────────────────────────────────────────────────────

def plot_distributions(df: pd.DataFrame, output_dir: str) -> list[str]:
    """Save histogram + KDE for each numeric column. Returns list of file paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    numeric = df.select_dtypes(include="number")
    for col in numeric.columns:
        fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)
        data = numeric[col].dropna()
        ax.hist(data, bins="auto", density=True, alpha=0.6, color="steelblue", label="Histogram")
        try:
            from scipy.stats import gaussian_kde  # soft dep; fallback to seaborn
            kde = gaussian_kde(data)
            x = np.linspace(data.min(), data.max(), 300)
            ax.plot(x, kde(x), color="darkorange", linewidth=2, label="KDE")
        except Exception:
            sns.kdeplot(data, ax=ax, color="darkorange", linewidth=2, label="KDE")
        ax.set_title(f"Distribution — {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend()
        fig.tight_layout()
        path = str(out / f"dist_{col}.png")
        fig.savefig(path, dpi=PLOT_DPI)
        plt.close(fig)
        saved.append(path)
    return saved


# ── 7. Correlation heatmap ────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str) -> str:
    """Save a Seaborn correlation heatmap. Returns the saved file path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=CORRELATION_FIGSIZE)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    path = str(out / "correlation.png")
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)
    return path


# ── 8. Target analysis ────────────────────────────────────────────────────────

def plot_target_analysis(df: pd.DataFrame, target_col: str, output_dir: str) -> str:
    """Save a class-count bar chart (classification) or histogram (regression)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    task = detect_task_type(df, target_col)
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)
    if task == "classification":
        counts = df[target_col].value_counts()
        counts.plot(kind="bar", ax=ax, color="steelblue", edgecolor="black")
        ax.set_title(f"Class Distribution — {target_col}")
        ax.set_xlabel(target_col)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=45)
    else:
        data = df[target_col].dropna()
        ax.hist(data, bins="auto", color="steelblue", edgecolor="black")
        ax.set_title(f"Target Distribution — {target_col}")
        ax.set_xlabel(target_col)
        ax.set_ylabel("Frequency")
    fig.tight_layout()
    path = str(out / "target_analysis.png")
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)
    return path


# ── 9. Task type detection ────────────────────────────────────────────────────

def detect_task_type(df: pd.DataFrame, target_col: str) -> str:
    """Return 'classification' or 'regression' based on target column characteristics."""
    col = df[target_col]
    n_unique = col.nunique()
    if col.dtype == object or col.dtype.name == "category":
        return "classification"
    if n_unique <= CLASSIFICATION_THRESHOLD:
        return "classification"
    return "regression"


# ── 10. Feature correlations ──────────────────────────────────────────────────

def compute_feature_correlations(df: pd.DataFrame, target_col: str) -> pd.Series:
    """Return Pearson correlations of all numeric features with the target, sorted descending."""
    numeric = df.select_dtypes(include="number")
    if target_col not in numeric.columns:
        # Encode target if categorical for a rough correlation proxy
        encoded = pd.factorize(df[target_col])[0]
        corrs = numeric.corrwith(pd.Series(encoded, name=target_col))
    else:
        corrs = numeric.drop(columns=[target_col], errors="ignore").corrwith(numeric[target_col])
    return corrs.abs().sort_values(ascending=False)
