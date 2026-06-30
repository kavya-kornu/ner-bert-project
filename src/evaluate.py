"""
Evaluation and visualization utilities for the NER model:
confusion matrix, training/validation loss curves, and F1-score trends.
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_loss_curves(train_loss, val_loss, save_path="results/loss_curve.png"):
    plt.figure(figsize=(8, 5))
    plt.plot(train_loss, label="Training Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_f1_trend(f1_scores, save_path="results/f1_trend.png"):
    plt.figure(figsize=(8, 5))
    plt.plot(f1_scores, marker="o", color="seagreen")
    plt.xlabel("Epoch")
    plt.ylabel("Validation F1-score")
    plt.title("Validation F1-score over Epochs")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, labels, save_path="results/confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
