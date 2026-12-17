# SignBridge AI

**Your AI interpreter that bridges signers and non-signers.**

SDG 10: Reduced Inequalities | SDG 4: Quality Education

Prepared by Anjana Satheesh Nair, UG Third Year Student at KSD's Model College.

---

## About

Sign language is the main way many deaf and hard-of-hearing people communicate, but most people around them do not understand it. SignBridge AI uses an ordinary camera to recognise hand signs and turn them into text. It also works as a practice partner, so people can learn signs and get instant feedback.

SignBridge both **translates** and **teaches**: it helps signers be understood today and helps everyone else learn to understand them.

## Features

| Part | What it does |
| --- | --- |
| **Recogniser** | Reads a hand sign from the camera and shows the matching letter as text. |
| **Tutor** | Shows a sign, watches the learner's attempt and says whether it was correct. |
| **Coach** | Tracks practice, streaks and weak signs, and suggests what to practise next. |

## How It Works

1. **See**: the camera captures the user's hand.
2. **Find the hand**: MediaPipe marks key points (fingertips and joints) so the model looks at hand shape, not the background.
3. **Recognise**: a trained scikit-learn classifier compares the hand shape with the signs it has learned and picks the best match.
4. **Respond**: the letter appears on screen. In Learn mode the app also says whether the sign matched the requested one.

## Prototype Scope

- Fingerspelling (letters A-Z) only
- Starts with American Sign Language (ASL)
- Results shown with accuracy and a confusion matrix
- Words, sentences and Indian Sign Language are future work

## Tech Stack

- Python
- Streamlit (app interface)
- MediaPipe (hand tracking)
- scikit-learn (classification model)
- CSV file (simple progress storage)

## Project Structure

```
SignBridge/
├── app.py                 # Streamlit app (Recogniser, Tutor and Coach)
├── train.py               # trains the sign classifier and reports accuracy
├── model.pkl              # the trained model, loaded by the app
├── confusion_matrix.png   # confusion matrix from the model's test results
└── README.md
```

## Getting Started

1. **Install dependencies**
   ```bash
   pip install streamlit mediapipe scikit-learn
   ```
2. **(Optional) Retrain the model.** A trained `model.pkl` is already included, so you can skip this step.
   ```bash
   python train.py
   ```
3. **Run the app**
   ```bash
   streamlit run app.py
   ```
4. Allow camera access when your browser asks, and keep your hand clearly in view.

## Tips for Best Results

- Use good, even lighting.
- Keep your hand centred and fully visible, with a plain background if possible.
- Hold each sign steady for a moment.

## Challenges and Limitations

- **Lighting and camera quality** can affect recognition.
- **Real sign language is more than letters.** It also uses movement and facial expressions, so this prototype covers fingerspelling only.
- **Accuracy and trust.** Sign-language experts should check signs and results before any real-world use.
- **Privacy.** Camera data is sensitive; images should be processed on the device and not stored without consent.

## Future Scope

- Recognise full words and sentences from video, including movement and facial cues
- Add Indian Sign Language
- Convert text and speech into sign animations for two-way conversation
- Mobile app, school integration, and lessons built into the Coach

## Who It Helps

- **Primary users:** deaf and hard-of-hearing individuals, and people learning sign language (students, families, teachers).
- **Early adopters:** inclusive schools, NGOs working with the deaf, college accessibility cells, hospitals and customer-service desks.

## Business Model (summary)

A free basic version attracts users. Revenue comes from a premium learner subscription, licences for schools, NGOs and hospitals, and CSR-funded partnerships.

## SDG Alignment

- **SDG 10, Reduced Inequalities:** lowers the communication barrier faced by the deaf community.
- **SDG 4, Quality Education:** makes sign language easier to learn and teach, and supports inclusive classrooms.
