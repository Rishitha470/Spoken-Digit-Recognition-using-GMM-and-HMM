import numpy as np

def confusion_matrix(y_true, y_pred):
    cm = np.zeros((10,10), dtype=int)
    for t,p in zip(y_true,y_pred):
        cm[t,p]+=1
    return cm

def per_digit_accuracy(cm):
    acc = {}
    for i in range(10):
        total = cm[i].sum()
        acc[i] = cm[i][i]/total if total>0 else 0
    return acc

def overall_accuracy(y_true,y_pred):
    return np.mean(np.array(y_true)==np.array(y_pred))