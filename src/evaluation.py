import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    balanced_accuracy_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve,
)


def evaluate_model(model, X_test, y_test, task="binary", class_names=None):
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
    }

    if task == "binary" and hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = roc_auc_score(y_test, y_score)
        metrics["pr_auc"] = average_precision_score(y_test, y_score)

    per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)
    if class_names is not None:
        for name, score in zip(class_names, per_class_f1):
            safe_name = name.replace(" ", "_").replace("/", "_")
            metrics[f"f1_{safe_name}"] = float(score)
    else:
        for i, score in enumerate(per_class_f1):
            metrics[f"f1_class_{i}"] = float(score)

    return metrics, y_pred


def plot_confusion_matrix(y_true, y_pred, class_names, save_path, normalize=True):
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)
        fmt = ".2f"
    else:
        fmt = "d"

    n = len(class_names)
    fig_size = max(6, n * 0.6)
    plt.figure(figsize=(fig_size, fig_size))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, cbar=True)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix" + (" (normalized)" if normalize else ""))
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()


def plot_roc_pr(y_true, y_score, save_dir, prefix=""):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"ROC (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{prefix}roc_curve.png", dpi=100, bbox_inches="tight")
    plt.close()

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, label=f"PR (AP = {ap:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{prefix}pr_curve.png", dpi=100, bbox_inches="tight")
    plt.close()


def plot_feature_importance(model, feature_names, save_path, top_n=25):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef).ravel()
    else:
        return

    order = np.argsort(importances)[::-1][:top_n]
    plt.figure(figsize=(8, max(5, top_n * 0.3)))
    plt.barh(range(len(order)), importances[order][::-1], color="steelblue")
    plt.yticks(range(len(order)), [feature_names[i] for i in order][::-1])
    plt.xlabel("Importance")
    plt.title(f"Top-{top_n} feature importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()


def save_classification_report(y_true, y_pred, class_names, save_path):
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    with open(save_path, "w") as f:
        f.write(report)
