import json, shutil, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from config import MODEL_DIR, FIG_DIR, TARGET, TEST_SIZE
from data_loader import load_data

def evaluate_models():
    print("\n" + "=" * 60)
    print("EVALUATING MODELS")
    print("=" * 60)

    df, feats = load_data(validate=False)
    X, y = df[feats], df[TARGET]
    groups = df["exp"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    print(f"Train: {len(X_train):,} rows, Test: {len(X_test):,} rows")

    model_files = {
        "LinearRegression": "linearregression.pkl",
        "Ridge": "ridge.pkl",
        "Lasso": "lasso.pkl",
        "ElasticNet": "elasticnet.pkl",
        "RandomForest": "randomforest.pkl",
        "ExtraTrees": "extratrees.pkl",
        "XGBoost": "xgboost_model.pkl",
    }

    results, best_score = [], np.inf
    best_preds = None
    for name, fname in model_files.items():
        path = MODEL_DIR / fname
        if not path.exists():
            print(f"\n⚠️  {name} not found at {path}")
            continue
        print(f"\nEvaluating {name}...")
        model = joblib.load(path)
        if name == "XGBoost":
            imp = SimpleImputer(strategy="median")
            X_test_imp = imp.fit_transform(X_test)
            pred = model.predict(X_test_imp)
        else:
            pred = model.predict(X_test)
        metrics = {
            "model": name,
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "MAE": mean_absolute_error(y_test, pred),
            "R2": r2_score(y_test, pred),
        }
        results.append(metrics)
        if metrics["RMSE"] < best_score:
            best_score = metrics["RMSE"]
            best_preds = pred
        print(f"  RMSE: {metrics['RMSE']:.4f}, R2: {metrics['R2']:.4f}")

    results_df = pd.DataFrame(results).sort_values("RMSE")
    results_df.to_csv(MODEL_DIR / "evaluation_results.csv", index=False)

    if len(results) > 0:
        select_best(results_df.iloc[0])
        plot_comparison(results_df)
        if best_preds is not None:
            plot_predictions(y_test, best_preds, results_df.iloc[0]["model"])

    return results_df

def select_best(best):
    model_name = best["model"]
    fname_map = {
        "LinearRegression": "linearregression.pkl",
        "Ridge": "ridge.pkl",
        "Lasso": "lasso.pkl",
        "ElasticNet": "elasticnet.pkl",
        "RandomForest": "randomforest.pkl",
        "ExtraTrees": "extratrees.pkl",
        "XGBoost": "xgboost_model.pkl",
    }
    src = MODEL_DIR / fname_map[model_name]
    if src.exists():
        shutil.copy2(src, MODEL_DIR / "best_model.pkl")
        print(f"\n Copied best model to {MODEL_DIR / 'best_model.pkl'}")
    meta = {
        "model": model_name,
        "RMSE": float(best["RMSE"]),
        "MAE": float(best.get("MAE", np.nan)),
        "R2": float(best.get("R2", np.nan)),
    }
    with open(MODEL_DIR / "best_model_metadata.json", "w") as f:
        json.dump(meta, f, indent=4)
    print(f"\n Best model: {model_name} (RMSE: {best['RMSE']:.4f})")

def plot_comparison(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))
    ax1.bar(df["model"], df["RMSE"], color='steelblue')
    ax1.set_ylabel("RMSE")
    ax1.set_title("Model Comparison (RMSE)")
    ax1.tick_params(axis='x', rotation=30)
    ax2.bar(df["model"], df["R2"], color='darkorange')
    ax2.set_ylabel("R²")
    ax2.set_title("Model Comparison (R²)")
    ax2.tick_params(axis='x', rotation=30)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png", dpi=150)
    plt.close()
    print(f"Saved comparison plot to {FIG_DIR / 'model_comparison.png'}")

def plot_predictions(y_true, y_pred, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))
    ax1.scatter(y_true, y_pred, alpha=0.5, s=10)
    ax1.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    ax1.set_xlabel("Actual")
    ax1.set_ylabel("Predicted")
    ax1.set_title(f"{model_name} - Predicted vs Actual")
    residuals = y_true - y_pred
    ax2.hist(residuals, bins=50, edgecolor='black', color='steelblue')
    ax2.axvline(0, color='red', linestyle='--', lw=2)
    ax2.set_xlabel("Residual")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "best_model_diagnostics.png", dpi=150)
    plt.close()
    print(f"Saved diagnostics plot to {FIG_DIR / 'best_model_diagnostics.png'}")

if __name__ == "__main__":
    evaluate_models()
