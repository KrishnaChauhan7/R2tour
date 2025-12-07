# train_model.py

import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

from data_prep import build_visits_dataset
from config import MODEL_PATH, MODELS_DIR, RANDOM_STATE


def train_r2tour_model():
    df = build_visits_dataset()

    X = df.drop("attraction_id", axis=1)
    y = df["attraction_id"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    categorical_features = ["age_group", "sex", "companion", "tour_type", "season"]
    numeric_features = ["avg_temp_c", "avg_precip_mm"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = LGBMClassifier(
        random_state=RANDOM_STATE,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=-1,
    )

    clf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    micro_f1 = f1_score(y_test, y_pred, average="micro")
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print("R2Tour (synthetic) evaluation:")
    print(f"  Accuracy : {acc:.3f}")
    print(f"  Micro-F1 : {micro_f1:.3f}")
    print(f"  Macro-F1 : {macro_f1:.3f}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_r2tour_model()
