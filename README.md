# Autonomous EDA Agent

An AI-powered exploratory data analysis agent that automatically analyses any CSV, JSON, or Excel dataset, generates visualisations, and produces written insights using Google Gemini.

---

## Features

- **Zero-config analysis** — point it at a file and get a full EDA in seconds
- **10 analysis tools** — missing values, outlier detection (IQR), descriptive stats, skewness/kurtosis
- **Auto-generated plots** — distribution histograms + KDE, correlation heatmap, target analysis chart
- **Task-type detection** — automatically identifies classification vs regression problems
- **Feature correlation ranking** — finds the most predictive columns for your target
- **Gemini-powered insights** — one focused LLM call turns raw stats into plain-English findings
- **Markdown report** — structured `REPORT.md` with embedded plot references and recommendations
- **Streamlit UI** — drag-and-drop interface with tabbed results and a download button
- **CLI interface** — scriptable, CI-friendly command-line entry point
- **Graceful degradation** — every tool step is isolated; failures are logged and skipped

---

## Installation

```bash
git clone <repo-url>
cd autonomous-eda-agent
pip install -r requirements.txt
```

---

## Gemini API Setup

1. Get a free API key at [aistudio.google.com](https://aistudio.google.com)
2. Copy the example env file and add your key:

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your key>
```

> The agent works without a key — LLM insights will show a fallback message, but all computed analysis still runs.

---

## Usage

### CLI

```bash
# Basic analysis
python main.py --dataset sample_data/iris.csv --target species

# Open the report automatically when done
python main.py --dataset data.csv --target price --open

# Without a target column
python main.py --dataset data.csv
```

### Streamlit UI

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

1. Upload a CSV / JSON / Excel file
2. Select your target column (optional)
3. Click **Run EDA**
4. Explore results across the Overview, Plots, Insights, and Report tabs
5. Download `REPORT.md`

---

## Sample Output

<!-- Replace with your own demo GIF -->
![Demo](https://via.placeholder.com/800x400?text=Demo+GIF+goes+here)

**Console output:**
```
============================================================
  Autonomous EDA Agent
============================================================
  Dataset : sample_data/iris.csv
  Target  : species
============================================================

[Step 1] Load dataset ...
  Loaded 'iris.csv' — shape: (150, 5)
  ✓ done

[Step 2] Describe dataset ...
  ✓ done

...

[Step 10] Generate LLM insights (Gemini)
  ✓ done

[Step 11] Build Markdown report
  ✓ Report saved → outputs/REPORT.md

✅ EDA complete.
```

---

## Project Structure

```
autonomous-eda-agent/
├── main.py              # CLI: python main.py --dataset data.csv --target col
├── agent.py             # EDAAgent class — orchestrates the full pipeline
├── tools.py             # 10 pure-pandas EDA tool functions
├── llm.py               # Gemini API wrapper (single insights call)
├── report.py            # Markdown report builder
├── app.py               # Streamlit UI
├── config.py            # Constants, paths, env config
├── sample_data/
│   └── iris.csv         # Built-in test dataset (150 rows, 5 columns)
├── outputs/
│   ├── plots/           # Generated PNG plots (auto-created)
│   └── REPORT.md        # Generated report (auto-created)
├── .env.example         # Copy to .env and add your Gemini key
├── requirements.txt
├── .gitignore
└── README.md
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
