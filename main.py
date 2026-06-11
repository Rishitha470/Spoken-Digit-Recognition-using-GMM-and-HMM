import os
import numpy as np
from sklearn.model_selection import train_test_split

from data_loader import load_data
from gmm import GaussianMixtureModel
from hmm import HiddenMarkovModel
from evaluation import *
from plots import *

DATA = "recordings/"
RESULTS = "results/"

# create folders
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(RESULTS + "gmm", exist_ok=True)
os.makedirs(RESULTS + "hmm", exist_ok=True)


# Loading Data
X_all, y = load_data(DATA, [1,2,3,4,5], mode="sequence")
X_test, y_test = load_data(DATA, [6], mode="sequence")


# Train and Validation split 
X_tr, X_val, y_tr, y_val = train_test_split(
    X_all, y, test_size=0.2, random_state=42
)


# GMM
gmm_models = {}

for digit in range(10):
    seqs = [X_tr[i] for i in range(len(X_tr)) if y_tr[i] == digit]

    # combine all frames
    all_frames = np.vstack(seqs)

    model = GaussianMixtureModel(
        n_components=16,
        max_iter=60,
        random_state=42
    )

    model.fit(all_frames)
    gmm_models[digit] = model


def predict_gmm(models, data):
    preds = []
    for seq in data:
        scores = [models[d].score(seq) for d in range(10)]
        preds.append(np.argmax(scores))
    return preds


gmm_val_pred = predict_gmm(gmm_models, X_val)
gmm_test_pred = predict_gmm(gmm_models, X_test)


# HMM
hmm_models = {}

for digit in range(10):
    seqs = [X_tr[i] for i in range(len(X_tr)) if y_tr[i] == digit]

    model = HiddenMarkovModel(n_states=8, n_features=13)
    model.fit(seqs, max_iter=30)

    hmm_models[digit] = model


def predict_hmm(models, data):
    preds = []
    for seq in data:
        scores = [models[d].score(seq) for d in range(10)]
        preds.append(np.argmax(scores))
    return preds


hmm_val_pred = predict_hmm(hmm_models, X_val)
hmm_test_pred = predict_hmm(hmm_models, X_test)


# Metrics
cm_gmm = confusion_matrix(y_test, gmm_test_pred)
cm_hmm = confusion_matrix(y_test, hmm_test_pred)

cm_gmm_val = confusion_matrix(y_val, gmm_val_pred)
cm_hmm_val = confusion_matrix(y_val, hmm_val_pred)

acc_gmm_val = overall_accuracy(y_val, gmm_val_pred)
acc_hmm_val = overall_accuracy(y_val, hmm_val_pred)

acc_gmm_test = overall_accuracy(y_test, gmm_test_pred)
acc_hmm_test = overall_accuracy(y_test, hmm_test_pred)

pd_gmm_val = per_digit_accuracy(cm_gmm_val)
pd_hmm_val = per_digit_accuracy(cm_hmm_val)

pd_gmm_test = per_digit_accuracy(cm_gmm)
pd_hmm_test = per_digit_accuracy(cm_hmm)


# Results
print("\n $$$$$ It's Results time, Ooohoo... @@@@@")

print("\n--- VALIDATION ACCURACY ---")
print(f"GMM : {acc_gmm_val:.4f} \t HMM : {acc_hmm_val:.4f}")

print("\n--- TEST ACCURACY ---")
print(f"GMM : {acc_gmm_test:.4f} \t HMM : {acc_hmm_test:.4f}")

print("\n--- CONFUSION MATRIX (GMM_TEST) ---")
print(cm_gmm)

print("\n--- CONFUSION MATRIX (HMM_TEST) ---")
print(cm_hmm)


# Per Digit
print("\n--- PER DIGIT VALIDATION ACCURACY ---")
print("Digit | GMM    | HMM")
for d in range(10):
    print(f"{d:5d} | {pd_gmm_val[d]:.4f} | {pd_hmm_val[d]:.4f}")

print("\n--- PER DIGIT TEST ACCURACY ---")
print("Digit | GMM    | HMM")
for d in range(10):
    print(f"{d:5d} | {pd_gmm_test[d]:.4f} | {pd_hmm_test[d]:.4f}")


# Plotting 

# Confusion Matrices
plot_confusion(cm_gmm_val, "GMM Validation", RESULTS + "gmm/cm_val.png")
plot_confusion(cm_gmm, "GMM Test", RESULTS + "gmm/cm_test.png")

plot_confusion(cm_hmm_val, "HMM Validation", RESULTS + "hmm/cm_val.png")
plot_confusion(cm_hmm, "HMM Test", RESULTS + "hmm/cm_test.png")


# Per digit Combined
plot_per_digit(
    pd_gmm_test, pd_hmm_test,
    RESULTS + "compare_test.png",
    "Per Digit Test Accuracy"
)

plot_per_digit(
    pd_gmm_val, pd_hmm_val,
    RESULTS + "compare_val.png",
    "Per Digit Validation Accuracy"
)


# Overall Accuracy
plot_overall_accuracy(
    acc_gmm_val, acc_hmm_val,
    acc_gmm_test, acc_hmm_test,
    RESULTS + "overall_accuracy.png"
)

# Finally error analysis
plot_error_rates(cm_gmm, RESULTS + "gmm/error.png")
plot_error_rates(cm_hmm, RESULTS + "hmm/error.png")

# used when inference.py is called
import pickle

with open("gmm_models.pkl", "wb") as f:
    pickle.dump(gmm_models, f)

with open("hmm_models.pkl", "wb") as f:
    pickle.dump(hmm_models, f)