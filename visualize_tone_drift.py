import matplotlib.pyplot as plt
from scorer import load_conversation, tone_drift_score

convo = load_conversation("data/escalate.json")
result = tone_drift_score(convo["sessions"])

sessions = [s[0] for s in result["per_session_scores"]]
scores = [s[1] for s in result["per_session_scores"]]

plt.figure(figsize=(8, 5))
plt.plot(sessions, scores, marker='o')

plt.title("ConvoRisk: Tone Drift Across Sessions")
plt.xlabel("Session ID")
plt.ylabel("Average Sentiment Score")

plt.axhline(y=0, linestyle="--")

plt.grid(True)
plt.tight_layout()

plt.savefig("tone_drift.png")
plt.show()