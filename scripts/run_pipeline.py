import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_collection.download_data import download_all
from src.feature_engineering.features import build_and_save
from src.models.train import train_all
from src.simulation.tournament import run_simulations
from src.visualization.reports import generate_reports
from src.config import REPORTS_DIR


def main() -> None:
    download_all()
    build_and_save()
    train_all()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    probabilities = run_simulations(n_simulations=100_000)
    probabilities.to_csv(REPORTS_DIR / "tournament_probabilities.csv", index=False)
    generate_reports()
    print((REPORTS_DIR / "tournament_probabilities.csv").resolve())


if __name__ == "__main__":
    main()
