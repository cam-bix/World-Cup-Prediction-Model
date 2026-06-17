from pathlib import Path

RANDOM_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
SHOOTOUTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"
GOALSCORERS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv"

DATA_SOURCES = {
    "results": {
        "url": RESULTS_URL,
        "file": "results.csv",
        "description": "International football results from 1872 onward.",
    },
    "shootouts": {
        "url": SHOOTOUTS_URL,
        "file": "shootouts.csv",
        "description": "Penalty shootout winners for international matches.",
    },
    "goalscorers": {
        "url": GOALSCORERS_URL,
        "file": "goalscorers.csv",
        "description": "International goal scorers and own-goal/penalty flags.",
    },
}
