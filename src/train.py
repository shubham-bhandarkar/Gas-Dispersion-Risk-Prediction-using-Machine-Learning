import joblib
import optuna
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from tqdm import tqdm

from config import MODEL_DIR, TARGET, CV_SPLITS, N_TRIALS
from data_loader import load_data

# base trainer
class BaseTrainer:
    def __init__(self, name, cv_splits=CV_SPLITS):
        self.name = name
        self.cv_splits = cv_splits
        self.X = self.y = self.groups = self.features = None

    def load_data(self):
        df, feats = load_data(validate=False)
        self.features = feats
        self.X = df[feats].copy()
        self.y = df[TARGET].copy()
        self.groups = df["exp"].copy()

    def get_cv(self):
        return GroupKFold(n_splits=self.cv_splits)

    def rmse(self, y_true, y_pred):
        return np.sqrt(mean_squared_error(y_true, y_pred))

    def evaluate(self, model, X, y):
        pred = model.predict(X)
        return {
            "RMSE": self.rmse(y, pred),
            "MAE": mean_absolute_error(y, pred),
            "R2": r2_score(y, pred)
        }

# sklearn linear trainers
class SklearnTrainer(BaseTrainer):
    def __init__(self, name, model_cls, params, scale):
        super().__init__(name)
        self.model_cls = model_cls
        self.params = params
        self.scale = scale

    def train(self, **kwargs):
        self.load_data()
        params = {**self.params, **kwargs}
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if self.scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", self.model_cls(**params)))
        pipe = Pipeline(steps)

        cv = self.get_cv()
        scores = cross_val_score(
            pipe, self.X, self.y, groups=self.groups,
            cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        pipe.fit(self.X, self.y)
        joblib.dump(pipe, MODEL_DIR / f"{self.name.lower()}.pkl")
        return {
            "model": self.name,
            "RMSE": -scores.mean(),
            "RMSE_std": scores.std(),
            "params": params
        }

# tree trainers with optuna 
class TreeTrainer(BaseTrainer):
    def __init__(self, name, model_cls):
        super().__init__(name)
        self.model_cls = model_cls

    def objective(self, trial, X, y, groups):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "random_state": 42,
            "n_jobs": -1
        }
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", self.model_cls(**params))
        ])
        cv = self.get_cv()
        scores = cross_val_score(
            pipe, X, y, groups=groups,
            cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        return -scores.mean()

    def train(self, n_trials=20):
        self.load_data()
        study = optuna.create_study(direction="minimize")
        # wrap optimize with tqdm
        for _ in tqdm(range(n_trials), desc=f"Optuna {self.name}"):
            study.optimize(
                lambda trial: self.objective(trial, self.X, self.y, self.groups),
                n_trials=1
            )
        # final model
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", self.model_cls(**study.best_params, random_state=42, n_jobs=-1))
        ])
        pipe.fit(self.X, self.y)
        joblib.dump(pipe, MODEL_DIR / f"{self.name.lower()}.pkl")
        return {
            "model": self.name,
            "RMSE": study.best_value,
            "params": study.best_params,
            "n_trials": n_trials
        }

# XGBoost trainer 
class XGBoostTrainer(BaseTrainer):
    def __init__(self):
        super().__init__("XGBoost")

    def objective(self, trial, X, y, groups):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1
        }
        cv = self.get_cv()
        scores = []
        for train_idx, val_idx in cv.split(X, y, groups):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            imp = SimpleImputer(strategy="median")
            X_train = imp.fit_transform(X_train)
            X_val = imp.transform(X_val)
            model = XGBRegressor(**params)
            model.fit(X_train, y_train)
            pred = model.predict(X_val)
            scores.append(self.rmse(y_val, pred))
        return np.mean(scores)

    def train(self, n_trials=30):
        self.load_data()
        study = optuna.create_study(direction="minimize")
        for _ in tqdm(range(n_trials), desc="Optuna XGBoost"):
            study.optimize(
                lambda trial: self.objective(trial, self.X, self.y, self.groups),
                n_trials=1
            )
        params = study.best_params
        params.update({
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1
        })
        imp = SimpleImputer(strategy="median")
        X_imp = imp.fit_transform(self.X)
        model = XGBRegressor(**params)
        model.fit(X_imp, self.y)
        joblib.dump(model, MODEL_DIR / "xgboost_model.pkl")
        return {
            "model": self.name,
            "RMSE": study.best_value,
            "params": study.best_params,
            "n_trials": n_trials
        }

# main loop
def train_all_models():
    print("\n" + "=" * 60)
    print("TRAINING ALL MODELS")
    print("=" * 60)
    results = []

    linear_models = [
        ("LinearRegression", LinearRegression, {}, True),
        ("Ridge", Ridge, {"alpha": 1.0}, True),
        ("Lasso", Lasso, {"alpha": 0.001}, True),
        ("ElasticNet", ElasticNet, {"alpha": 0.001, "l1_ratio": 0.5}, True),
    ]
    for name, cls, params, scale in linear_models:
        print(f"\nTraining {name}...")
        trainer = SklearnTrainer(name, cls, params, scale)
        results.append(trainer.train())

    print("\nTraining RandomForest...")
    trainer = TreeTrainer("RandomForest", RandomForestRegressor)
    results.append(trainer.train(n_trials=N_TRIALS["RandomForest"]))

    print("\nTraining ExtraTrees...")
    trainer = TreeTrainer("ExtraTrees", ExtraTreesRegressor)
    results.append(trainer.train(n_trials=N_TRIALS["ExtraTrees"]))

    print("\nTraining XGBoost...")
    trainer = XGBoostTrainer()
    results.append(trainer.train(n_trials=N_TRIALS["XGBoost"]))

    df = pd.DataFrame(results).sort_values("RMSE")
    df.to_csv(MODEL_DIR / "all_results.csv", index=False)
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(df)
    return df

if __name__ == "__main__":
    train_all_models()