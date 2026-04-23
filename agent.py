"""Core EDA agent — orchestrates tools, LLM, and report builder."""

from __future__ import annotations

import traceback
from typing import Optional

import llm
import report
import tools
from config import PLOTS_DIR


class EDAAgent:
    """Autonomous EDA agent that runs a full analysis pipeline on a dataset."""

    def __init__(self, dataset_path: str, target_col: Optional[str] = None) -> None:
        self.dataset_path = dataset_path
        self.target_col = target_col
        self._results: dict = {}

    # ── helpers ──────────────────────────────────────────────────────────────

    def _step(self, n: int, label: str) -> None:
        print(f"\n[Step {n}] {label} ...", flush=True)

    def _ok(self, msg: str = "done") -> None:
        print(f"  ✓ {msg}", flush=True)

    def _warn(self, label: str, exc: Exception) -> None:
        print(f"  ⚠  {label} failed — skipping. ({type(exc).__name__}: {exc})", flush=True)

    def _run_step(self, n: int, label: str, fn, *args, **kwargs):
        """Execute a tool step, log the result, and swallow errors gracefully."""
        self._step(n, label)
        try:
            result = fn(*args, **kwargs)
            self._ok()
            return result
        except Exception as exc:
            self._warn(label, exc)
            traceback.print_exc()
            return None

    # ── main entry point ──────────────────────────────────────────────────────

    def run(self) -> dict:
        """Execute the full EDA pipeline and return the results dict."""
        r = self._results
        plots_list: list[str] = []

        # 1 — Load
        df = self._run_step(1, "Load dataset", tools.load_dataset, self.dataset_path)
        if df is None:
            raise RuntimeError("Cannot proceed — dataset failed to load.")
        r["dataset_path"] = self.dataset_path

        # 2 — Describe
        desc = self._run_step(2, "Describe dataset", tools.describe_dataset, df)
        r["description"] = desc

        # 3 — Missing values
        missing = self._run_step(3, "Detect missing values", tools.detect_missing, df)
        r["missing"] = missing.to_dict() if missing is not None else {}

        # 4 — Outliers
        outliers = self._run_step(4, "Detect outliers (IQR)", tools.detect_outliers, df)
        r["outliers"] = outliers or {}

        # 5 — Stats
        stats = self._run_step(5, "Compute descriptive stats", tools.compute_stats, df)
        r["stats"] = stats.to_dict() if stats is not None else {}

        # 6 — Distribution plots
        dist_paths = self._run_step(
            6, "Plot distributions", tools.plot_distributions, df, str(PLOTS_DIR)
        )
        if dist_paths:
            plots_list.extend(dist_paths)
        r["dist_plots"] = dist_paths or []

        # 7 — Correlation heatmap
        corr_path = self._run_step(
            7, "Plot correlation heatmap", tools.plot_correlation_heatmap, df, str(PLOTS_DIR)
        )
        if corr_path:
            plots_list.append(corr_path)
        r["corr_plot"] = corr_path

        # 8 — Target analysis (optional)
        if self.target_col:
            task_type = tools.detect_task_type(df, self.target_col)
            r["task_type"] = task_type
            target_path = self._run_step(
                8,
                f"Plot target analysis ({task_type})",
                tools.plot_target_analysis,
                df,
                self.target_col,
                str(PLOTS_DIR),
            )
            if target_path:
                plots_list.append(target_path)
            r["target_plot"] = target_path
        else:
            r["task_type"] = None
            r["target_plot"] = None

        # 9 — Feature correlations (optional)
        if self.target_col:
            feat_corr = self._run_step(
                9,
                "Compute feature correlations",
                tools.compute_feature_correlations,
                df,
                self.target_col,
            )
            r["feature_correlations"] = feat_corr.to_dict() if feat_corr is not None else {}
        else:
            r["feature_correlations"] = {}

        r["plots"] = plots_list

        # 10 — LLM insights
        self._step(10, "Generate LLM insights (Gemini)")
        summary = {
            "description": r.get("description"),
            "missing_summary": {
                col: v
                for col, v in (r.get("missing") or {}).get("missing_pct", {}).items()
                if v > 0
            },
            "outlier_summary": {
                col: d["outlier_count"]
                for col, d in (r.get("outliers") or {}).items()
                if d["outlier_count"] > 0
            },
            "stats_sample": {
                k: v
                for k, v in list((r.get("stats") or {}).items())[:6]
            },
            "task_type": r.get("task_type"),
            "target_col": self.target_col,
            "top_feature_correlations": dict(
                list((r.get("feature_correlations") or {}).items())[:5]
            ),
        }
        insights = llm.get_insights(summary)
        r["insights"] = insights
        self._ok()

        # 11 — Build report
        self._step(11, "Build Markdown report")
        report_path = report.build_report(r, plots_list, insights)
        r["report_path"] = report_path
        self._ok(f"Report saved → {report_path}")

        print("\n✅ EDA complete.\n", flush=True)
        return r
