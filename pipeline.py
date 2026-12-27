"""Stratified model selection and an untouched final test set."""
from pathlib import Path
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from cohort import generate, SEED

ROOT = Path(__file__).parent
OUT = ROOT / "output"


def segments(frame):
    with sqlite3.connect(":memory:") as db:
        frame.to_sql("accounts", db, index=False)
        return pd.read_sql_query((ROOT / "analysis.sql").read_text(), db)


def split(frame):
    train, holdout = train_test_split(frame, test_size=.4, random_state=SEED, stratify=frame.churn)
    valid, test = train_test_split(holdout, test_size=.5, random_state=SEED, stratify=holdout.churn)
    return train, valid, test


def features(frame):
    return frame.drop(columns=["account_id", "churn"])


def preprocess(x):
    categorical = x.select_dtypes(include="object").columns.tolist()
    numeric = x.columns.difference(categorical).tolist()
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)
    ])


def candidates():
    yield "Logistic regression", LogisticRegression(max_iter=1000)
    yield "Decision tree", DecisionTreeClassifier(max_depth=6, min_samples_leaf=35, random_state=SEED)
    yield "Random forest", RandomForestClassifier(n_estimators=160, min_samples_leaf=5, random_state=SEED)
    yield "Extra trees", ExtraTreesClassifier(n_estimators=160, min_samples_leaf=5, random_state=SEED)
    for depth in [2, 4]:
        yield f"XGBoost depth {depth}", XGBClassifier(
            max_depth=depth, learning_rate=.06, n_estimators=160, random_state=SEED,
            eval_metric="logloss", n_jobs=2, tree_method="hist")


def measure(model, frame):
    prob = model.predict_proba(features(frame))[:, 1]
    y = frame.churn
    return {"roc_auc": round(float(roc_auc_score(y, prob)), 4),
            "average_precision": round(float(average_precision_score(y, prob)), 4),
            "brier_loss": round(float(brier_score_loss(y, prob)), 4)}


def train():
    OUT.mkdir(exist_ok=True)
    df = generate()
    assert df.account_id.is_unique
    train_set, valid, test = split(df)
    x = features(train_set)
    ranking = []
    models = {}
    for name, algo in candidates():
        model = make_pipeline(preprocess(x), algo).fit(x, train_set.churn)
        ranking.append({"model": name, **measure(model, valid)})
        models[name] = model
    ranking.sort(key=lambda row: row["roc_auc"], reverse=True)
    name = ranking[0]["model"]
    final = models[name]
    report = dict(rows=len(df), features=x.shape[1], churn_rate=round(df.churn.mean(), 4),
                  sizes=[len(train_set), len(valid), len(test)], validation=ranking,
                  selected=name, test=measure(final, test))
    # Default values for partial API requests come only from the training split.
    defaults = {k: (v.mode().iat[0] if v.dtype == "object" else float(v.median()))
                for k, v in x.items()}
    joblib.dump((final, defaults, name), OUT / "pipeline.joblib")
    segments(df).to_csv(OUT / "segments.csv", index=False)
    df.to_csv(OUT / "accounts.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def load():
    path = OUT / "pipeline.joblib"
    if not path.exists():
        raise FileNotFoundError("Run python pipeline.py first.")
    return joblib.load(path)


def score(bundle, changes):
    model, defaults, name = bundle
    if not set(changes) <= set(defaults):
        raise ValueError("Unknown feature")
    row = pd.DataFrame([{**defaults, **changes}])
    return dict(model=name, probability=round(float(model.predict_proba(row)[0, 1]), 5),
                defaulted_fields=sorted(set(defaults) - set(changes)))


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
