import numpy as np
import librosa

# extract MFCC features (captures spectral characteristics of speech)
def extract_sequence(path):
    y, sr = librosa.load(path, sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    # normalize MFCCs to reduce speaker and recording variations (important for HMM)
    mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / \
       (mfcc.std(axis=1, keepdims=True) + 1e-10)
    return mfcc.T

# compute fixed-length feature by averaging MFCC over time (used for GMM)
def extract_fixed(path):
    y, sr = librosa.load(path, sr=22050)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    # keep raw MFCC (no CMVN for GMM)
    return mfcc.mean(axis=1)