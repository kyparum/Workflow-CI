"""
modelling.py - dipanggil oleh MLProject (mlflow run) pada workflow CI.
Melatih ulang Random Forest pada data hasil preprocessing dan mencatat
parameter, metrik, serta model ke MLflow (autolog).
"""
import argparse
import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

TARGET = "Potability"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="water_potability_preprocessing")
    ap.add_argument("--n_estimators", type=int, default=200)
    ap.add_argument("--max_depth", type=int, default=15)
    ap.add_argument("--min_samples_split", type=int, default=5)
    ap.add_argument("--min_samples_leaf", type=int, default=1)
    return ap.parse_args()


def main():
    args = parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(base, args.data_dir)

    train = pd.read_csv(os.path.join(data_dir, "water_potability_train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "water_potability_test.csv"))
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    # Eksperimen ditentukan oleh `mlflow run --experiment-name ...` (lihat workflow CI)
    mlflow.sklearn.autolog(log_models=True)  # model tersimpan di artifact path "model"

    # Saat dijalankan lewat `mlflow run`, run sudah aktif dan akan dilanjutkan di sini.
    with mlflow.start_run():
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        f1_score(y_test, pred)
        precision_score(y_test, pred)
        recall_score(y_test, pred)
        print(f"Akurasi data uji: {acc:.4f}")


if __name__ == "__main__":
    main()
