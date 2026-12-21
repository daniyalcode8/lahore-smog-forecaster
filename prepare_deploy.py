"""
Prepare the project for deployment (Streamlit Community Cloud / GitHub).

Run from the project folder with the venv active:   python prepare_deploy.py

It does three things:
  1. Writes requirements.txt with the EXACT library versions installed on your PC
     (the saved model files must be read by the same versions that created them).
  2. Writes a .gitignore so the virtual environment is not uploaded.
  3. Checks that every file the dashboard needs exists and how big the files are.
"""
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_PACKAGES = ["streamlit", "pandas", "numpy", "matplotlib", "seaborn", "scikit-learn", "xgboost", "joblib"]

print(f"Python on this PC: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
print("  -> choose the SAME minor version (for example 3.%d) in Streamlit's Advanced settings.\n" % sys.version_info.minor)

# 1) requirements.txt with exact versions
lines = [f"{pkg}=={version(pkg)}" for pkg in APP_PACKAGES]
(ROOT / "requirements.txt").write_text("\n".join(lines) + "\n")
print("requirements.txt written:")
for l in lines:
    print("  ", l)

# 2) .gitignore
(ROOT / ".gitignore").write_text("venv/\n.venv/\n__pycache__/\n*.pyc\n.ipynb_checkpoints/\n.DS_Store\n")
print("\n.gitignore written (venv and cache folders will not be uploaded).")

# 3) required files
required = [
    "app.py", "src/__init__.py", "src/features.py", "src/evaluation.py", "src/categories.py",
    "data/processed/lahore_clean.csv",
    "models/best_model.pkl", "models/final_model.pkl", "models/model_info.json",
    "reports/model_comparison.csv", "reports/test_predictions.csv", "reports/seasonal_results.csv",
    "reports/category_accuracy.csv", "reports/group_importance.csv", "reports/feature_importance.csv",
]
optional = ["models/horizon_models_train.pkl", "models/horizon_models_final.pkl", "models/horizon_info.json",
            "reports/horizon_results.csv"]

print("\nRequired files:")
problems = 0
for p in required:
    f = ROOT / p
    if f.exists():
        print(f"  OK       {p}  ({f.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"  MISSING  {p}")
        problems += 1
print("\n3-day forecast files (optional, from notebook 04):")
for p in optional:
    f = ROOT / p
    print(f"  {'OK     ' if f.exists() else 'MISSING'}  {p}")

big = [p for p in list((ROOT / "models").glob("*")) + list((ROOT / "data").rglob("*")) if p.is_file() and p.stat().st_size > 25e6]
if big:
    print("\nNOTE: these files are larger than 25 MB, so the GitHub website upload will refuse them.")
    print("Use the git command line instead (steps in README.md). GitHub's hard limit is 100 MB per file.")
    for p in big:
        print(f"  {p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.1f} MB")

print("\nResult:", "READY to upload." if problems == 0 else f"{problems} required file(s) missing: run the notebooks first.")
