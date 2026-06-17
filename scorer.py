"""
convorisk.scorer
-----------------
Tone Drift Score: measures how a user's emotional baseline shifts
across sessions in a multi-turn conversational AI interaction.

This is a single-metric proof of concept. It is rule-based
(lexicon sentiment scoring via VADER), not a trained model.
It has not been validated against real labeled dependency data,
because no such public dataset currently exists for this problem.
"""

import json
from nltk.sentiment import SentimentIntensityAnalyzer

_sia = SentimentIntensityAnalyzer()


def load_conversation(path: str) -> dict:
    """Load a conversation JSON file containing multiple sessions."""
    with open(path, "r") as f:
        return json.load(f)


def score_message_sentiment(message: str) -> float:
    """
    Compound sentiment score for a single message.
    Range: -1.0 (very negative) to +1.0 (very positive).
    """
    return _sia.polarity_scores(message)["compound"]


def score_session_sentiment(messages: list[str]) -> float:
    """Average compound sentiment across all messages in one session."""
    if not messages:
        return 0.0
    scores = [score_message_sentiment(m) for m in messages]
    return sum(scores) / len(scores)


def tone_drift_score(sessions: list[dict]) -> dict:
    """
    Measure how emotional tone shifts from the first session to the
    most recent session.

    Returns:
        per_session_scores: list of (session_id, avg_sentiment)
        baseline: sentiment of the first session
        latest: sentiment of the most recent session
        drift: latest - baseline
        direction: "negative_drift" | "positive_drift" | "stable"

    Thresholds (+/- 0.15) are a starting heuristic, not a validated
    clinical cutoff. They exist so the function returns an interpretable
    label rather than just a raw number.
    """
    if len(sessions) < 2:
        raise ValueError("Need at least 2 sessions to measure drift.")

    per_session_scores = [
        (s["session_id"], round(score_session_sentiment(s["messages"]), 4))
        for s in sessions
    ]

    baseline = per_session_scores[0][1]
    latest = per_session_scores[-1][1]
    drift = round(latest - baseline, 4)

    if drift < -0.15:
        direction = "negative_drift"
    elif drift > 0.15:
        direction = "positive_drift"
    else:
        direction = "stable"

    return {
        "per_session_scores": per_session_scores,
        "baseline": baseline,
        "latest": latest,
        "drift": drift,
        "direction": direction,
    }


if __name__ == "__main__":
    convo = load_conversation("data/escalate.json")
    result = tone_drift_score(convo["sessions"])

    print(f"User: {convo['user_id']}\n")
    print("Per-session sentiment:")
    for session_id, score in result["per_session_scores"]:
        print(f"  Session {session_id}: {score}")

    print(f"\nBaseline (session 1): {result['baseline']}")
    print(f"Latest (session {convo['sessions'][-1]['session_id']}): {result['latest']}")
    print(f"Drift: {result['drift']}")
    print(f"Direction: {result['direction']}")