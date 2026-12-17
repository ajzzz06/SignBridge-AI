"""
SignBridge AI - app.py
Run with:  streamlit run app.py
Tabs: Recognise (Recogniser), Learn (Tutor), Coach (progress + weakest letters)
"""
import os
import random
from datetime import datetime

import cv2
import joblib
import numpy as np
import pandas as pd
import mediapipe as mp
import streamlit as st

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LEARN_LETTERS = [l for l in LETTERS if l not in ("J", "Z")]
LOG_FILE = "progress.csv"   # our simple "database"

st.set_page_config(page_title="SignBridge AI", page_icon="🤟")


# ---------- Load model and hand tracker (once) ----------
@st.cache_resource
def load_tools():
    model = joblib.load("model.pkl")
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                     min_detection_confidence=0.5)
    return model, hands


model, hands = load_tools()


def predict_letter(photo):
    """Take a camera photo, return (letter, confidence) or (None, None) if no hand found."""
    img = cv2.imdecode(np.frombuffer(photo.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    result = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not result.multi_hand_landmarks:
        return None, None
    pts = np.array([[p.x, p.y, p.z] for p in result.multi_hand_landmarks[0].landmark])
    pts = pts - pts[0]
    pts = pts / (np.abs(pts).max() + 1e-6)
    probs = model.predict_proba([pts.flatten()])[0]
    best = probs.argmax()
    return model.classes_[best], probs[best]


def log_attempt(target, predicted):
    """Save one practice attempt to the CSV file."""
    row = pd.DataFrame([{
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target": target,
        "predicted": predicted,
        "correct": int(target == predicted),
    }])
    row.to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False)


# ---------- Page ----------
st.title("🤟 SignBridge AI")
st.caption("Your AI interpreter that bridges signers and non-signers.")
st.info("Tip: use good light, keep your hand in the middle of the frame, plain background. "
        "Prototype: ASL fingerspelling (A-Z) only.")

tab1, tab2, tab3 = st.tabs(["Recognise", "Learn", "Coach"])

# ---------- Tab 1: Recogniser ----------
with tab1:
    st.subheader("Show a sign, see the letter")
    photo = st.camera_input("Take a photo of your hand sign", key="recognise_cam")
    if photo:
        letter, conf = predict_letter(photo)
        if letter is None:
            st.warning("No hand found. Try again with better light.")
        else:
            st.success(f"Letter: **{letter}**  (confidence {conf*100:.0f}%)")

# ---------- Tab 2: Tutor ----------
with tab2:
    st.subheader("Practise a sign")
    if "n" not in st.session_state:
        st.session_state.n = 0
        st.session_state.target = random.choice(LEARN_LETTERS)
        st.session_state.logged = -1

    st.markdown(f"### Make the sign for: **{st.session_state.target}**")
    attempt = st.camera_input("Take a photo of your attempt", key=f"learn_cam_{st.session_state.n}")

    if attempt:
        letter, conf = predict_letter(attempt)
        if letter is None:
            st.warning("No hand found. Try again.")
        else:
            if letter == st.session_state.target:
                st.success(f"Correct! 🎉 I saw **{letter}**.")
            else:
                st.error(f"Not quite. I saw **{letter}**, you needed **{st.session_state.target}**.")
            if st.session_state.logged != st.session_state.n:   # log only once per attempt
                log_attempt(st.session_state.target, letter)
                st.session_state.logged = st.session_state.n

    if st.button("Next letter ➡️"):
        st.session_state.n += 1
        st.session_state.target = random.choice(LEARN_LETTERS)
        st.rerun()

# ---------- Tab 3: Coach ----------
with tab3:
    st.subheader("Your progress")
    if not os.path.exists(LOG_FILE):
        st.write("No practice yet. Try the Learn tab first!")
    else:
        df = pd.read_csv(LOG_FILE)
        c1, c2 = st.columns(2)
        c1.metric("Total attempts", len(df))
        c2.metric("Overall accuracy", f"{df['correct'].mean()*100:.0f}%")

        # Current streak = correct answers in a row, counted from the latest attempt
        streak = 0
        for ok in df["correct"][::-1]:
            if ok == 1:
                streak += 1
            else:
                break
        st.metric("Current streak 🔥", streak)

        per_letter = (df.groupby("target")["correct"].mean() * 100).round(0)
        st.bar_chart(per_letter)

        weakest = per_letter.sort_values().head(3).index.tolist()
        st.warning(f"Coach says: practise these next → **{', '.join(weakest)}**")
