import numpy as np
import matplotlib.pyplot as plt
import os

def compute_importance(model, preprocessor, feature_names):
    if not hasattr(model, "feature_importances_"):
        raise AttributeError("Model does not provide feature_importances_ attribute.")

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_importances = importances[indices]
    sorted_names = [feature_names[i] for i in indices]

    top = list(zip(sorted_names[:10], sorted_importances[:10]))
    print("\nTop Features:")
    for name, val in top:
        print(f"{name:25s} {val:.4f}")

    return importances, feature_names


def plot_importance(importances, feature_names, top_n=15, out_path="figures/feature_importance.png"):
    idx = np.argsort(importances)[-top_n:]
    plt.figure(figsize=(8, 6))
    plt.barh(range(len(idx)), importances[idx], color="teal")
    plt.yticks(range(len(idx)), [feature_names[i] for i in idx])
    plt.title(f"Top {top_n} Feature Importances")
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"Saved feature importance plot → {out_path}")
