"""Markdown report builder."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from config import REPORT_PATH, REPORT_TITLE


def build_report(results: dict, plots_list: list[str], insights_str: str) -> str:
    """Generate REPORT.md from EDA results and return the saved file path."""
    lines: list[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── Title ─────────────────────────────────────────────────────────────────
    lines += [
        f"# {REPORT_TITLE}",
        f"*Generated: {now}*",
        f"*Dataset: {results.get('dataset_path', 'unknown')}*",
        "",
    ]

    # ── 1. Dataset Overview ───────────────────────────────────────────────────
    lines += ["## 1. Dataset Overview", ""]
    desc = results.get("description") or {}
    if desc:
        lines += [
            f"| Property | Value |",
            f"|----------|-------|",
            f"| Rows | {desc.get('n_rows', '—')} |",
            f"| Columns | {desc.get('n_cols', '—')} |",
            f"| Memory Usage | {desc.get('memory_usage_kb', '—')} KB |",
            f"| Numeric Columns | {len(desc.get('numeric_cols', []))} |",
            f"| Categorical Columns | {len(desc.get('categorical_cols', []))} |",
            "",
        ]
        if desc.get("dtypes"):
            lines += ["**Column dtypes:**", ""]
            lines += ["| Column | dtype |", "|--------|-------|"]
            for col, dtype in desc["dtypes"].items():
                lines.append(f"| {col} | {dtype} |")
            lines.append("")

    task_type = results.get("task_type")
    target_col = results.get("description", {}) and None  # resolved below
    if task_type:
        lines += [f"**Task type:** {task_type}", ""]

    # ── 2. Missing Values ─────────────────────────────────────────────────────
    lines += ["## 2. Missing Values", ""]
    missing = results.get("missing") or {}
    m_count = missing.get("missing_count", {})
    m_pct = missing.get("missing_pct", {})
    m_sugg = missing.get("fill_suggestion", {})
    if m_count:
        lines += ["| Column | Missing Count | Missing % | Suggestion |",
                  "|--------|--------------|-----------|------------|"]
        for col in m_count:
            lines.append(
                f"| {col} | {m_count.get(col, 0)} | {m_pct.get(col, 0)}% | {m_sugg.get(col, '—')} |"
            )
        lines.append("")
    else:
        lines += ["*No missing value data available.*", ""]

    # ── 3. Outliers ───────────────────────────────────────────────────────────
    lines += ["## 3. Outlier Detection (IQR Method)", ""]
    outliers = results.get("outliers") or {}
    if outliers:
        lines += ["| Column | Outlier Count | Outlier % | Lower Bound | Upper Bound |",
                  "|--------|--------------|-----------|-------------|-------------|"]
        for col, d in outliers.items():
            lines.append(
                f"| {col} | {d['outlier_count']} | {d['outlier_pct']}% "
                f"| {d['lower_bound']} | {d['upper_bound']} |"
            )
        lines.append("")
    else:
        lines += ["*No outlier data available.*", ""]

    # ── 4. Descriptive Statistics ─────────────────────────────────────────────
    lines += ["## 4. Descriptive Statistics", ""]
    stats = results.get("stats") or {}
    if stats:
        stat_keys = ["mean", "std", "min", "50%", "max", "median", "skewness", "kurtosis"]
        available = [k for k in stat_keys if k in stats]
        cols_list = list(next(iter(stats.values())).keys()) if stats else []
        header = "| Column | " + " | ".join(available) + " |"
        sep = "|--------|" + "|".join(["-------"] * len(available)) + "|"
        lines += [header, sep]
        for col in cols_list:
            row = f"| {col} |"
            for k in available:
                val = stats.get(k, {}).get(col, "—")
                row += f" {val} |"
            lines.append(row)
        lines.append("")
    else:
        lines += ["*No statistics available.*", ""]

    # ── 5. Plots ──────────────────────────────────────────────────────────────
    lines += ["## 5. Plots", ""]
    if plots_list:
        for p in plots_list:
            rel = Path(p).name
            label = rel.replace(".png", "").replace("_", " ").title()
            lines += [f"### {label}", f"![{label}](plots/{rel})", ""]
    else:
        lines += ["*No plots generated.*", ""]

    # ── 6. Key Insights ───────────────────────────────────────────────────────
    lines += ["## 6. Key Insights (Gemini)", ""]
    lines += [insights_str or "*No insights available.*", ""]

    # ── 7. Recommendations ───────────────────────────────────────────────────
    lines += ["## 7. Recommendations", ""]
    recs: list[str] = []

    # Missing value recommendations
    m_pct_vals = m_pct or {}
    high_missing = [c for c, v in m_pct_vals.items() if float(v) > 20]
    low_missing = [c for c, v in m_pct_vals.items() if 0 < float(v) <= 20]
    if high_missing:
        recs.append(f"- **Drop or carefully impute** columns with >20% missing: {', '.join(high_missing)}.")
    if low_missing:
        recs.append(f"- **Impute** columns with <20% missing using median/mode: {', '.join(low_missing)}.")

    # Outlier recommendations
    high_outliers = [c for c, d in outliers.items() if d["outlier_pct"] > 5]
    if high_outliers:
        recs.append(f"- **Investigate outliers** in: {', '.join(high_outliers)} (>5% of rows affected).")

    # Skewness recommendations
    skew_data = stats.get("skewness", {})
    skewed = [c for c, v in skew_data.items() if abs(float(v)) > 1]
    if skewed:
        recs.append(f"- **Apply log/sqrt transform** to highly skewed columns: {', '.join(skewed)}.")

    # Feature correlation
    feat_corr = results.get("feature_correlations") or {}
    if feat_corr:
        top = list(feat_corr.items())[:3]
        top_str = ", ".join(f"{c} ({v:.3f})" for c, v in top)
        recs.append(f"- **Top predictive features**: {top_str}.")

    if not recs:
        recs.append("- Dataset appears clean. Proceed with modelling.")

    lines += recs + [""]

    # ── Write file ────────────────────────────────────────────────────────────
    content = "\n".join(lines)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(content, encoding="utf-8")
    return str(REPORT_PATH)
