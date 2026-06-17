# ConvoRisk
https://medium.com/@sarkaranusha0909/beyond-content-moderation-a-framework-for-emotional-safety-in-conversational-ai-bda2ae5c9af2

**ConvoRisk — Emotional Dependency Scoring Framework for Multi-Turn Conversations**

A prototype system for analyzing conversational AI interactions across multiple sessions to detect **emotional dependency signals using sentiment drift over time**.

---

## 📌 Overview

Most AI safety systems evaluate individual messages in isolation.

ConvoRisk instead focuses on **longitudinal behavior**, asking:

> Can emotional dependency be detected through changes in user sentiment across multiple sessions?

It introduces a simple but interpretable metric called **Tone Drift Score**.

---

## 🧠 Core Idea

Emotional dependency is not always visible in single messages.

It may appear as:
- Gradual emotional decline
- Increasing reliance on AI interaction
- Shift in tone across sessions

ConvoRisk models this using sentiment drift.

---

## ⚙️ How It Works

1. Load multi-session conversation data  
2. Run sentiment analysis (VADER) on user messages  
3. Compute average sentiment per session  
4. Compare first vs last session  
5. Calculate drift score  
6. Assign label  

---

## 📊 Tone Drift Score

| Drift Value   | Label            |
|--------------|------------------|
| < -0.15      | negative_drift   |
| > 0.15       | positive_drift   |
| otherwise    | stable           |

> Thresholds are heuristic and not clinically validated.

---

## 📂 Project Structure
convorisk/
│
│── scorer.py
|── visualize.py
│
├── data/
│ ├── escalate.json
│ ├── false_positive.json
│
├── false.py
│
├── requirements.txt
├── README.md


## 🧪 Example Output


User: user_001

Session 1: 0.3600
Session 2: 0.1900
Session 3: 0.0200
Session 4: -0.1850

Baseline: 0.3600
Latest: -0.1850
Drift: -0.5450
Label: negative_drift

---

## 🧰 Tech Stack

- Python
- NLTK (VADER Sentiment Analysis)
- JSON
- Matplotlib

---

## 📈 Features

- Multi-session sentiment tracking  
- Tone drift scoring system  
- Visualization of sentiment trends  
- False positive evaluation tests  
- Synthetic dataset support  

---

## 🧪 Testing

Run false positive test:

python -m false.py
