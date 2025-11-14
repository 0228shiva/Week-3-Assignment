import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def train_gbm(X_train, y_train, preprocessor, n_estimators=200, learning_rate=0.05,
              max_depth=3, subsample=0.9, early_stopping=False, random_state=42):
    params = dict(
    n_estimators=n_estimators,
    learning_rate=learning_rate,
    max_depth=max_depth,
    subsample=subsample,
    random_state=random_state
)

    if early_stopping:
        params.update({
            "n_iter_no_change": 10,
            "validation_fraction": 0.1
        })

    model = GradientBoostingClassifier(**params)
    model.fit(X_train, y_train)
    return model



def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "y_true": y_test.tolist(),
        "y_pred": y_pred.tolist(),
        "y_proba": y_proba.tolist()
    }

    print("\nModel Evaluation:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k:10s}: {v:.4f}")
    return metrics
