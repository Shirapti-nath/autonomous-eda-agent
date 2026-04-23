import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
BASE_DIR = Path(__file__).parent
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORT_PATH = OUTPUTS_DIR / "REPORT.md"
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"

# Auto-create output directories
OUTPUTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

# Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"

# EDA settings
CLASSIFICATION_THRESHOLD = 20   # unique values <= this → classification
PLOT_FIGSIZE = (10, 6)
PLOT_DPI = 100
CORRELATION_FIGSIZE = (12, 10)

# Report
REPORT_TITLE = "Autonomous EDA Report"
