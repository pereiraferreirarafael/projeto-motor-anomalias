import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODEL_PATH
from src.utils.preprocessing import FEATURE_COLS

CLASS_NAMES = {
    0: "Normal",
    1: "Desbalanceamento",
    2: "Superaquecimento",
    3: "Falha mecânica",
}

PARAM_DIST = {
    "clf__n_estimators": [100, 200, 300, 500],
    "clf__max_depth": [None, 10, 20, 30],
    "clf__min_samples_split": [2, 5, 10],
    "clf__min_samples_leaf": [1, 2, 4],
    "clf__max_features": ["sqrt", "log2", 0.3, 0.5],
}

def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

def cross_validate_model(X, y, cv: int = 5) -> dict:
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    pipeline = make_pipeline()
    
    scores = cross_validate(
        pipeline, X, y, cv=skf, scoring=["accuracy", "f1_macro"], n_jobs=-1
    )
    
    return {
        "accuracy_mean": float(scores["test_accuracy"].mean()),
        "accuracy_std": float(scores["test_accuracy"].std()),
        "f1_macro_mean": float(scores["test_f1_macro"].mean()),
        "f1_macro_std": float(scores["test_f1_macro"].std()),
    }

def tune_hyperparameters(
    X_train, y_train, n_iter: int = 30, cv: int = 5
) -> tuple[Pipeline, dict, float]:
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    pipeline = make_pipeline()
    
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=PARAM_DIST,
        n_iter=n_iter,
        cv=skf,
        scoring="f1_macro",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    
    search.fit(X_train, y_train)
    
    return search.best_estimator_, search.best_params_, float(search.best_score_)

def train(X_train, y_train) -> Pipeline:
    pipeline = make_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline

def evaluate_model(model, X_test, y_test, label_names: list = None) -> dict:
    y_pred = model.predict(X_test)
    
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "classification_report": classification_report(
            y_test, y_pred, target_names=label_names, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

def save_pipeline(pipeline: Pipeline, path: str = MODEL_PATH) -> None:
    joblib.dump(pipeline, path)

def load_pipeline(path: str = MODEL_PATH) -> Pipeline:
    return joblib.load(path)