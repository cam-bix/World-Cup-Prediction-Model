from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR


def plot_model_evaluation(report_path: Path = REPORTS_DIR / "model_evaluation.csv") -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(report_path)
    df = df.dropna(subset=["log_loss"])
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df.sort_values("log_loss"), x="log_loss", y="model", color="#2f6f73")
    plt.title("Model Log Loss")
    plt.tight_layout()
    output = FIGURES_DIR / "model_log_loss.png"
    plt.savefig(output, dpi=160)
    plt.close()
    return output


def plot_feature_importance(model_path: Path = MODELS_DIR / "match_outcome_model.joblib") -> Path | None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    estimator = getattr(model, "named_steps", {}).get("model", model)
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None and hasattr(estimator, "estimators_"):
        for fitted in estimator.estimators_:
            inner = getattr(fitted, "named_steps", {}).get("model", fitted)
            importances = getattr(inner, "feature_importances_", None)
            if importances is not None:
                break
    if importances is None:
        return None
    df = pd.DataFrame({"feature": feature_columns, "importance": importances}).sort_values("importance", ascending=False).head(25)
    plt.figure(figsize=(10, 8))
    sns.barplot(data=df, x="importance", y="feature", color="#7a4e9b")
    plt.title("Top Feature Importances")
    plt.tight_layout()
    output = FIGURES_DIR / "feature_importance.png"
    plt.savefig(output, dpi=160)
    plt.close()
    return output


def plot_tournament_probabilities(report_path: Path = REPORTS_DIR / "tournament_probabilities.csv") -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(report_path).sort_values("winning_world_cup", ascending=False).head(16)
    plt.figure(figsize=(10, 7))
    sns.barplot(data=df, x="winning_world_cup", y="team", color="#d08a2f")
    plt.title("World Cup Championship Probability")
    plt.xlabel("Probability")
    plt.tight_layout()
    output = FIGURES_DIR / "championship_probabilities.png"
    plt.savefig(output, dpi=160)
    plt.close()
    return output


def write_interactive_table(report_path: Path = REPORTS_DIR / "tournament_probabilities.csv") -> Path:
    df = pd.read_csv(report_path)
    html_table = df.to_html(index=False, classes="sortable", float_format="{:.3%}".format)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>World Cup Simulation Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #172026; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #ddd; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ cursor: pointer; background: #f3f5f6; }}
  </style>
</head>
<body>
  <h1>World Cup Simulation Report</h1>
  {html_table}
  <script>
    document.querySelectorAll('th').forEach((th, idx) => th.addEventListener('click', () => {{
      const table = th.closest('table');
      const rows = Array.from(table.querySelectorAll('tbody tr'));
      const numeric = idx > 0;
      rows.sort((a, b) => {{
        const av = a.children[idx].innerText.replace('%', '');
        const bv = b.children[idx].innerText.replace('%', '');
        return numeric ? parseFloat(bv) - parseFloat(av) : av.localeCompare(bv);
      }});
      rows.forEach(row => table.querySelector('tbody').appendChild(row));
    }}));
  </script>
</body>
</html>"""
    output = REPORTS_DIR / "tournament_report.html"
    output.write_text(html, encoding="utf-8")
    return output


def generate_reports() -> list[Path]:
    outputs = [plot_model_evaluation()]
    feature_path = plot_feature_importance()
    if feature_path:
        outputs.append(feature_path)
    if (REPORTS_DIR / "tournament_probabilities.csv").exists():
        outputs.append(plot_tournament_probabilities())
        outputs.append(write_interactive_table())
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate charts and HTML reports.")
    parser.parse_args()
    for path in generate_reports():
        print(path)


if __name__ == "__main__":
    main()
