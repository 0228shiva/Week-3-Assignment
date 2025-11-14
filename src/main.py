import os
import json
import pandas as pd
from datetime import datetime
import eda, preprocessing, model_gbm, feature_importance, utils

def main():
    data_path = "data/raw/heart_disease.csv"
    target = "condition"

    if not os.path.exists(data_path):
        raise FileNotFoundError("Dataset not found in data/raw/. Please add heart_disease.csv.")

    df = pd.read_csv(data_path)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # EDA
    print("Exploratory Data Analysis")
    summary = eda.quick_summary(df, target)
    eda.classic_plots(df, target, "figures/eda_plots.png")
    eda.run_all_eda(df, target, save_dir="figures/eda")
    with open("figures/eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Preprocessing
    print("Data preprocessing")
    X_train, X_test, y_train, y_test, preprocessor, features = preprocessing.split_and_build(df, target)

    train_df = pd.DataFrame(X_train, columns=features)
    train_df[target] = y_train
    test_df = pd.DataFrame(X_test, columns=features)
    test_df[target] = y_test
    train_df.to_csv("data/processed/train.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)

    # Model training
    print("Model training")
    model = model_gbm.train_gbm(
        X_train, y_train, preprocessor,
        n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.9
    )

    # Evaluation
    print("Model evaluation")
    results = model_gbm.evaluate(model, X_test, y_test)
    utils.plot_confusion_matrix(results["y_true"], results["y_pred"], "figures/confusion_matrix.png")
    utils.plot_roc_curve(results["y_true"], results["y_proba"], "figures/roc_curve.png")

    with open("figures/test_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # Feature importance
    print("Feature importance analysis")
    importances, names = feature_importance.compute_importance(model, preprocessor, features)
    feature_importance.plot_importance(importances, names, top_n=15, out_path="figures/feature_importance.png")

    log = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": results,
        "features_used": features[:10]
    }

    with open("logs/training.log", "a") as f:
        f.write(json.dumps(log) + "\n")

    print("All steps completed successfully.")


if __name__ == "__main__":
    main()
