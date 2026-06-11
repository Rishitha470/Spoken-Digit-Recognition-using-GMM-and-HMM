# Spoken Digit Recognition using GMM and HMM

## Overview

This project implements a Spoken Digit Recognition system capable of identifying spoken digits (0–9) from audio recordings. The system uses Mel-Frequency Cepstral Coefficients (MFCCs) for feature extraction and compares two probabilistic machine learning approaches: Gaussian Mixture Models (GMM) and Hidden Markov Models (HMM).

The objective is to evaluate the effectiveness of static and sequence-based probabilistic models for speech recognition and analyze their performance on multi-speaker audio data.

## Features

* MFCC-based audio feature extraction
* From-scratch implementation of Gaussian Mixture Models (GMM)
* From-scratch implementation of Hidden Markov Models (HMM)
* Spoken digit classification for digits 0–9
* Model evaluation using validation and test datasets
* Confusion matrix and per-digit performance analysis
* Inference pipeline for predicting digits from unseen audio recordings

## Dataset

The dataset consists of voice recordings from multiple speakers pronouncing digits from 0 to 9.

* Training Data: Speakers 1–5
* Test Data: Speaker 6
* Total Samples: Approximately 3000 audio recordings

## Methodology

### Feature Extraction

Audio recordings are converted into MFCC feature representations, which capture the spectral characteristics of speech and serve as input to the learning algorithms.

### Gaussian Mixture Models (GMM)

GMMs model the probability distribution of MFCC features for each digit class using a mixture of Gaussian distributions.

### Hidden Markov Models (HMM)

HMMs capture temporal dependencies within speech signals by modeling sequences of observations and hidden states, making them well-suited for speech recognition tasks.

## Evaluation Metrics

The models were evaluated using:

* Validation Accuracy
* Test Accuracy
* Confusion Matrix
* Per-Digit Classification Performance

## Results

The project provides a comparative analysis of GMM and HMM approaches to determine which model is better suited for spoken digit recognition and why.

## Technologies Used

* Python
* NumPy
* SciPy
* Librosa
* Matplotlib
* Seaborn

## Project Structure

```text
├── data/
├── src/
│   ├── feature_extraction.py
│   ├── gmm.py
│   ├── hmm.py
│   └── inference.py
├── report/
├── results/
└── README.md
```

## Key Learnings

* Audio signal preprocessing and feature extraction
* Probabilistic machine learning models
* Speech recognition fundamentals
* Sequence modeling using Hidden Markov Models
* Model evaluation and comparative analysis

## Future Improvements

* Deep Learning-based speech recognition models
* Speaker-independent digit recognition
* Noise-robust feature extraction techniques
* Real-time speech recognition interface


