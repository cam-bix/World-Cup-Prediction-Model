# World Cup Prediction Model

Production-oriented Python pipeline for predicting international football match outcomes and estimating each team's FIFA World Cup stage probabilities with Monte Carlo simulation.

## What This Project Builds

- Downloads real public international football datasets automatically.
- Cleans historical match results and engineers football features.
- Trains and compares Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM, and a soft-voting ensemble when optional libraries are installed.
- Predicts match probabilities for home win, draw, and away win.
- Simulates the 32-team World Cup tournament format with group and knockout stages.
- Produces model evaluation reports, feature importance charts, championship probability tables, and an interactive HTML report.

## Data Sources

The pipeline downloads these public datasets from the `martj42/international_results` GitHub repository:

- `results.csv`: international football results from 1872 onward.
- `shootouts.csv`: penalty shootout winners.
- `goalscorers.csv`: match goal scorers, penalties, and own-goal flags.

Source documentation is generated at `data/raw/SOURCES.md` after running the downloader.

The model computes Elo ratings, FIFA-style rank proxies, recent form, head-to-head performance, venue performance, confederation strength, and historical World Cup performance from the real match history. This avoids private API keys and keeps the pipeline reproducible.

## Project Structure

```text
world-cup-predictor/
├── data/
├── notebooks/
├── src/
│   ├── data_collection/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── models/
│   ├── simulation/
│   └── visualization/
├── reports/
├── tests/
├── requirements.txt
└── README.md
```

This repository folder is named `WorldCupPredict`; the internal structure matches the requested production package layout.

## Setup

Use Python 3.13 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `xgboost` or `lightgbm` are unavailable on your platform, the training script skips the unavailable model and still trains the remaining candidates.

## Reproduce The Full Pipeline

```bash
python scripts/run_pipeline.py
```

This single command performs:

1. Dataset download.
2. Feature engineering.
3. Model training and evaluation.
4. 100,000 tournament simulations.
5. Report and chart generation.

## Individual Commands

Download data:

```bash
python scripts/download_data.py
```

Build features:

```bash
python scripts/build_features.py
```

Train models:

```bash
python scripts/train.py
```

Predict one match:

```bash
python scripts/predict_match.py Brazil France --neutral
```

Run tournament simulation:

```bash
python scripts/simulate_tournament.py --n-simulations 100000
```

Generate charts and HTML report:

```bash
python scripts/generate_reports.py
```

## Outputs

- `models/match_outcome_model.joblib`: trained model bundle.
- `data/processed/match_features.csv`: match-level training dataset.
- `data/processed/team_snapshot.csv`: latest team feature snapshot.
- `reports/model_evaluation.csv`: accuracy, log loss, ROC-AUC, and cross-validation metrics.
- `reports/tournament_probabilities.csv`: probabilities for each tournament stage.
- `reports/tournament_report.html`: sortable interactive table.
- `reports/figures/model_log_loss.png`: model comparison chart.
- `reports/figures/feature_importance.png`: feature importance chart when the winning model exposes importances.
- `reports/figures/championship_probabilities.png`: top championship probabilities.

## Modeling Methodology

The target is a three-class result:

- `0`: home win
- `1`: draw
- `2`: away win

Features are computed only from information available before each match:

- Elo rating and Elo difference.
- FIFA-style estimated ranking from Elo strength.
- Recent form over last 5, 10, and 20 matches.
- Goals scored and conceded averages.
- Win and draw percentages.
- Venue-specific performance for home, away, and neutral matches.
- Confederation strength from historical results.
- Historical World Cup win percentage.
- Head-to-head history.

Models are evaluated with accuracy, log loss, one-vs-rest ROC-AUC, and 5-fold cross-validation. The best model is selected by test log loss and retrained on all available post-1993 data before being saved.

## Tournament Simulation

The default simulator uses the real 2022 FIFA World Cup group layout because it is complete and reproducible from public historical data. It handles:

- Group round-robin matches.
- Points, goal difference, goals-for, and random residual tie breaking.
- Round of 16, quarter-finals, semi-finals, and final.
- Knockout matches with draw probability redistributed to penalty/extra-time winners.

The output columns are:

- `advancing_from_groups`
- `reaching_quarter_finals`
- `reaching_semi_finals`
- `reaching_final`
- `winning_world_cup`

## Example Output

After running `python scripts/run_pipeline.py`, inspect:

```bash
python -c "import pandas as pd; print(pd.read_csv('reports/tournament_probabilities.csv').head(10).to_string(index=False))"
```

The exact probabilities vary if upstream datasets change, but the pipeline uses fixed random seeds for reproducible runs against the same raw data.

## Tests

```bash
pytest
```

## GitHub Deployment

Initialize and push after validating the pipeline:

```bash
git init
git add .
git commit -m "Build World Cup prediction pipeline"
git branch -M main
git remote add origin https://github.com/cam-bix/World-Cup-Prediction-Model.git
git push -u origin main
```

If GitHub authentication is required, sign in with your Git credential manager or provide a token through your configured Git workflow. Raw datasets, trained model artifacts, processed datasets, generated reports, caches, and virtual environments are intentionally excluded by `.gitignore`.
