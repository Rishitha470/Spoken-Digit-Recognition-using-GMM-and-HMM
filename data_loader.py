import os
from features import extract_sequence, extract_fixed

def parse(file):
    # extract digit and speaker id from filename
    parts = file.replace(".wav","").split("_")
    digit = int(parts[0])
    speaker = int(parts[1].replace("speaker",""))
    return digit, speaker

def load_data(path, speakers, mode="fixed"):
    X, y = [], []

    for f in os.listdir(path):
        if not f.endswith(".wav"): continue

        # filter files based on selected speakers
        digit, sp = parse(f)
        if sp not in speakers: continue

        full = os.path.join(path, f)
        
        # choose feature type based on model
        feat = extract_fixed(full) if mode=="fixed" else extract_sequence(full)

        X.append(feat)
        y.append(digit)

    return X, y