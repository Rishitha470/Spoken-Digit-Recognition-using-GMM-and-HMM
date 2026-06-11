import matplotlib.pyplot as plt
import numpy as np


# Single confusion matrix
def plot_confusion(cm, title, save_path):
    plt.figure(figsize=(6, 5))

    cmap = "cividis"
    plt.imshow(cm, cmap=cmap)

    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    # show all ticks clearly
    plt.xticks(np.arange(10))
    plt.yticks(np.arange(10))

    # annotate values
    for i in range(10):
        for j in range(10):
            plt.text(j, i, cm[i, j],
                     ha="center", va="center", fontsize=8)

    plt.colorbar()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# Per digit comparision
def plot_per_digit(gmm_acc, hmm_acc, save_path, title):
    x = np.arange(10)

    plt.figure(figsize=(8, 5))
    plt.bar(x - 0.2, list(gmm_acc.values()), width=0.4, label="GMM")
    plt.bar(x + 0.2, list(hmm_acc.values()), width=0.4, label="HMM")

    plt.xticks(x)  # show all digits 0–9
    plt.xlabel("Digit")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)  # proper scale

    plt.title(title)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# Overall Accuracy
def plot_overall_accuracy(gmm_val, hmm_val, gmm_test, hmm_test, path):
    labels = ["Validation", "Test"]
    gmm = [gmm_val, gmm_test]
    hmm = [hmm_val, hmm_test]

    x = np.arange(len(labels))

    plt.figure(figsize=(6, 4))
    plt.bar(x - 0.2, gmm, width=0.4, label="GMM")
    plt.bar(x + 0.2, hmm, width=0.4, label="HMM")

    plt.xticks(x, labels)
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)  # consistent scale

    plt.title("Overall Accuracy Comparison")
    plt.legend()

    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# Error Analysis
def plot_error_rates(cm, path):
    errors = []

    for i in range(10):
        total = cm[i].sum()
        correct = cm[i][i]
        errors.append(1 - (correct / total if total > 0 else 0))

    plt.figure(figsize=(8, 5))
    plt.bar(range(10), errors)

    plt.xticks(range(10))

    plt.xlabel("Digit")
    plt.ylabel("Error Rate")

    plt.ylim(0, 1)

    plt.title("Per Digit Error Rate")

    plt.tight_layout()
    plt.savefig(path)
    plt.close()