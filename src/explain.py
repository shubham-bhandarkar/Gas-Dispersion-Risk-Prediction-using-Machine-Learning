import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from xgboost import XGBRegressor
from config import MODEL_DIR, SHAP_DIR
from data_loader import load_data

def get_actual_model(model):
    if isinstance(model, Pipeline):
        # try to get the 'model' step
        if 'model' in model.named_steps:
            return model.named_steps['model'], True
        return model.steps[-1][1], True
    return model, False

def is_tree(m):
    return isinstance(m, (RandomForestRegressor, ExtraTreesRegressor, XGBRegressor))

def is_linear(m):
    return isinstance(m, (LinearRegression, Ridge, Lasso, ElasticNet))

def explain_model(n_samples=2000):
    print("\n" + "=" * 60)
    print("SHAP EXPLANATIONS")
    print("=" * 60)

    df, feats = load_data(validate=False)
    X = df[feats].copy()
    if len(X) > n_samples:
        X_sample = X.sample(n_samples, random_state=42)
        print(f"Using {n_samples:,} samples (out of {len(X):,})")
    else:
        X_sample = X
        print(f"Using all {len(X):,} samples")

    model_path = MODEL_DIR / "best_model.pkl"
    if not model_path.exists():
        print(f"\n No best model at {model_path}. Run evaluate.py first.")
        return
    model = joblib.load(model_path)
    print(f"Loaded: {model_path}")

    actual, is_pipe = get_actual_model(model)
    print(f"Model type: {type(actual).__name__}")

    imp = SimpleImputer(strategy="median")
    X_imp = imp.fit_transform(X_sample)

    if is_tree(actual):
        print("Using TreeExplainer...")
        explainer = shap.TreeExplainer(actual)
        shap_vals = explainer.shap_values(X_imp)
    elif is_linear(actual):
        print("Using LinearExplainer...")
        explainer = shap.LinearExplainer(actual, X_imp, feature_names=feats)
        shap_vals = explainer.shap_values(X_imp)
    else:
        print("Using KernelExplainer (fallback)...")
        if is_pipe:
            def pred_fn(X):
                return model.predict(X)
        else:
            def pred_fn(X):
                return actual.predict(imp.transform(X))
        bg = X_imp[:100] if len(X_imp) > 100 else X_imp
        explainer = shap.KernelExplainer(pred_fn, bg)
        shap_vals = explainer.shap_values(X_imp[:500] if len(X_imp) > 500 else X_imp)

    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]

    importance = pd.DataFrame({
        "feature": feats,
        "mean_abs_shap": np.abs(shap_vals).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(SHAP_DIR / "shap_importance.csv", index=False)
    print(f"Saved importance to {SHAP_DIR / 'shap_importance.csv'}")

    print("\nGenerating summary plot...")
    plt.figure(figsize=(10,8))
    shap.summary_plot(shap_vals, X_imp, feature_names=feats, show=False)
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "shap_summary.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved summary plot to {SHAP_DIR / 'shap_summary.png'}")

    print("Generating bar plot...")
    plt.figure(figsize=(10,8))
    shap.summary_plot(shap_vals, X_imp, feature_names=feats, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "shap_bar.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved bar plot to {SHAP_DIR / 'shap_bar.png'}")

    print("\nTop 10 features:")
    for _, row in importance.head(10).iterrows():
        print(f"  {row['feature']}: {row['mean_abs_shap']:.4f}")
    return importance

if __name__ == "__main__":
    explain_model()