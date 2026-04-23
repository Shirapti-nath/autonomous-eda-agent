"""Streamlit UI for the Autonomous EDA Agent."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Autonomous EDA Agent",
    page_icon="🔬",
    layout="wide",
)


def main() -> None:
    st.title("🔬 Autonomous EDA Agent")
    st.caption("Upload a dataset, pick a target column, and get a full exploratory analysis.")

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Configuration")
        uploaded = st.file_uploader(
            "Upload dataset",
            type=["csv", "json", "xlsx", "xls"],
            help="Supports CSV, JSON, and Excel files.",
        )
        target_col: str | None = None
        df_preview: pd.DataFrame | None = None

        if uploaded:
            try:
                ext = Path(uploaded.name).suffix.lower()
                if ext == ".csv":
                    df_preview = pd.read_csv(uploaded)
                elif ext == ".json":
                    df_preview = pd.read_json(uploaded)
                else:
                    df_preview = pd.read_excel(uploaded)
                uploaded.seek(0)

                cols = ["(none)"] + list(df_preview.columns)
                choice = st.selectbox("Target column", cols)
                target_col = None if choice == "(none)" else choice
            except Exception as exc:
                st.error(f"Could not preview file: {exc}")

        run_btn = st.button("▶ Run EDA", type="primary", disabled=uploaded is None)

    # ── Main panel ────────────────────────────────────────────────────────────
    if uploaded is None:
        st.info("Upload a dataset in the sidebar to get started.")
        return

    if df_preview is not None:
        with st.expander("Dataset preview", expanded=True):
            st.dataframe(df_preview.head(20), use_container_width=True)
            st.caption(f"Shape: {df_preview.shape[0]} rows × {df_preview.shape[1]} columns")

    if not run_btn:
        return

    # ── Run agent ─────────────────────────────────────────────────────────────
    progress = st.progress(0, text="Starting EDA…")
    status = st.empty()

    steps = [
        "Loading dataset",
        "Describing dataset",
        "Detecting missing values",
        "Detecting outliers",
        "Computing statistics",
        "Plotting distributions",
        "Plotting correlation heatmap",
        "Analysing target column",
        "Computing feature correlations",
        "Generating LLM insights",
        "Building report",
    ]
    total = len(steps)

    # Save upload to a temp file so the agent can read it
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    results: dict = {}
    error_msg: str | None = None

    try:
        # Patch agent to update progress bar per step
        import agent as agent_mod
        import tools

        original_step = agent_mod.EDAAgent._step

        step_counter = {"n": 0}

        def patched_step(self, n, label):  # noqa: ANN001
            step_counter["n"] = n
            pct = int((n - 1) / total * 100)
            progress.progress(pct, text=f"Step {n}/{total}: {label}")
            status.write(f"**{label}**")
            original_step(self, n, label)

        agent_mod.EDAAgent._step = patched_step

        eda = agent_mod.EDAAgent(tmp_path, target_col=target_col)
        results = eda.run()

        agent_mod.EDAAgent._step = original_step
        progress.progress(100, text="EDA complete!")
        status.empty()

    except Exception as exc:
        error_msg = str(exc)
        progress.empty()
        status.empty()
        st.error(f"EDA failed: {exc}")
        return

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_overview, tab_plots, tab_insights, tab_report = st.tabs(
        ["📊 Overview", "🖼 Plots", "💡 Insights", "📄 Report"]
    )

    # Overview tab
    with tab_overview:
        desc = results.get("description") or {}
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", desc.get("n_rows", "—"))
        col2.metric("Columns", desc.get("n_cols", "—"))
        col3.metric("Memory (KB)", desc.get("memory_usage_kb", "—"))
        col4.metric("Task Type", results.get("task_type") or "—")

        st.subheader("Missing Values")
        missing = results.get("missing") or {}
        if missing.get("missing_count"):
            st.dataframe(
                pd.DataFrame(missing).rename_axis("Column"),
                use_container_width=True,
            )

        st.subheader("Outliers (IQR)")
        outliers = results.get("outliers") or {}
        if outliers:
            st.dataframe(pd.DataFrame(outliers).T, use_container_width=True)

        st.subheader("Descriptive Statistics")
        stats = results.get("stats") or {}
        if stats:
            st.dataframe(pd.DataFrame(stats), use_container_width=True)

        if results.get("feature_correlations"):
            st.subheader("Feature Correlations with Target")
            fc = pd.Series(results["feature_correlations"]).sort_values(ascending=False)
            st.bar_chart(fc)

    # Plots tab
    with tab_plots:
        plots = results.get("plots") or []
        if not plots:
            st.info("No plots were generated.")
        else:
            # Show correlation heatmap first, then distributions, then target
            corr = results.get("corr_plot")
            target_plot = results.get("target_plot")
            dist_plots = results.get("dist_plots") or []

            if corr and Path(corr).exists():
                st.subheader("Correlation Heatmap")
                st.image(corr, use_container_width=True)

            if target_plot and Path(target_plot).exists():
                st.subheader("Target Analysis")
                st.image(target_plot, use_container_width=True)

            if dist_plots:
                st.subheader("Feature Distributions")
                cols = st.columns(2)
                for i, p in enumerate(dist_plots):
                    if Path(p).exists():
                        cols[i % 2].image(p, use_container_width=True)

    # Insights tab
    with tab_insights:
        insights = results.get("insights", "")
        if insights:
            st.markdown(insights)
        else:
            st.info("No insights available.")

    # Report tab
    with tab_report:
        report_path = results.get("report_path", "")
        if report_path and Path(report_path).exists():
            report_md = Path(report_path).read_text(encoding="utf-8")
            st.markdown(report_md, unsafe_allow_html=False)
            st.download_button(
                label="⬇ Download REPORT.md",
                data=report_md.encode("utf-8"),
                file_name="REPORT.md",
                mime="text/markdown",
            )
        else:
            st.info("Report not available.")


if __name__ == "__main__":
    main()
