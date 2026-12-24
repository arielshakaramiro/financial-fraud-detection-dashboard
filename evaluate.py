# © 2025 Ariel Shakaramiro - All rights reserved.
# Unauthorized copying or commercial use of this file is strictly prohibited.
"""
evaluate.py

Mengukur keempat model supervised pada beberapa pembagian data acak, dengan
preprocessing yang sama seperti di app. Satu pembagian saja bisa kebetulan bagus,
jadi yang dilaporkan rata-rata beserta nilai terendah dan tertingginya.

Jalankan: python evaluate.py
"""

from __future__ import annotations

import argparse
import statistics

import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from preprocessing.pipeline import clean_and_engineer_time, prepare_model_features

MODELS = {
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=100, max_depth=20, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "XGBoost": lambda: XGBClassifier(eval_metric="logloss", random_state=42),
    "LightGBM": lambda: LGBMClassifier(random_state=42, verbose=-1),
    "CatBoost": lambda: CatBoostClassifier(verbose=0, random_state=42),
}


def split(df: pd.DataFrame, seed: int):
    X = df.drop(columns=["is_fraud", "transaction_time"], errors="ignore")
    return train_test_split(X, df["is_fraud"], test_size=0.2, random_state=seed, stratify=df["is_fraud"])


def score(name: str, df: pd.DataFrame, seed: int) -> dict[str, float]:
    X_train, X_test, y_train, y_test = split(df, seed)
    X_train, encoders, scaler = prepare_model_features(X_train)
    X_test, _, _ = prepare_model_features(X_test, encoders=encoders, scaler=scaler)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    model = MODELS[name]().fit(X_train, y_train)
    predicted = model.predict(X_test)
    _, false_alarms, missed, _ = confusion_matrix(y_test, predicted).ravel()
    return {
        "precision": precision_score(y_test, predicted),
        "recall": recall_score(y_test, predicted),
        "f1": f1_score(y_test, predicted),
        "roc auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        "alarm palsu": int(false_alarms),
        "lolos": int(missed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi model pada beberapa pembagian data acak.")
    parser.add_argument("--data", default="data/creditcard_fraud_real_sample.csv")
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()

    df = clean_and_engineer_time(pd.read_csv(args.data))
    print(f"{len(df)} transaksi, {int(df['is_fraud'].sum())} penipuan, {args.splits} pembagian acak\n")
    for name in MODELS:
        runs = [score(name, df, seed) for seed in range(args.splits)]
        print(name)
        for metric in runs[0]:
            values = [r[metric] for r in runs]
            digits = 0 if isinstance(values[0], int) else 2
            print(
                f"  {metric:<12} rata-rata {statistics.mean(values):.{max(digits, 1)}f}"
                f"   ({min(values):.{digits}f} - {max(values):.{digits}f})"
            )


if __name__ == "__main__":
    main()
