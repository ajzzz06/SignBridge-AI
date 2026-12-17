"""
SignBridge AI - train.py
Step 1: read ASL alphabet images
Step 2: find the hand and get 21 key points with MediaPipe
Step 3: train a Random Forest to tell the letters apart
Step 4: print accuracy and save the confusion matrix picture

Dataset: Kaggle "ASL Alphabet" (grassknoted/asl-alphabet)
Put the folder so it looks like:  asl_alphabet_train/A/..., asl_alphabet_train/B/...
"""
import os
import cv2
import joblib
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

DATA_DIR = "asl_alphabet_train/asl_alphabet_train"  # change if your folder has a different name
PER_LETTER = 100                  # images per letter (100 is enough for a prototype)
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LEARN_LETTERS = [l for l in LETTERS if l not in ("J", "Z")]

hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                 min_detection_confidence=0.5)


def get_features(image_bgr):
    """Return 63 numbers (21 points x 3) describing the hand shape, or None if no hand."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in result.multi_hand_landmarks[0].landmark])
    pts = pts - pts[0]                      # move wrist to (0,0,0): position no longer matters
    pts = pts / (np.abs(pts).max() + 1e-6)  # scale: hand size no longer matters
    return pts.flatten()


X, y = [], []
for letter in LETTERS:
    folder = os.path.join(DATA_DIR, letter)
    files = sorted(os.listdir(folder))[:PER_LETTER]
    count = 0
    for f in files:
        img = cv2.imread(os.path.join(folder, f))
        if img is None:
            continue
        feats = get_features(img)
        if feats is not None:
            X.append(feats)
            y.append(letter)
            count += 1
    print(f"Letter {letter}: {count} usable images")

X, y = np.array(X), np.array(y)
print("Total samples:", len(X))

# 80% to learn from, 20% to test on
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("\nAccuracy:", round(accuracy_score(y_test, pred) * 100, 2), "%")

# Confusion matrix picture for your report
cm = confusion_matrix(y_test, pred, labels=LETTERS)
fig, ax = plt.subplots(figsize=(10, 9))
ConfusionMatrixDisplay(cm, display_labels=LETTERS).plot(ax=ax, colorbar=False)
plt.title("SignBridge AI - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion_matrix.png")

joblib.dump(model, "model.pkl")
print("Saved model.pkl")
