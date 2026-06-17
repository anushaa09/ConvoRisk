"""
tests.test_false_positive
--------------------------
Stress-tests the Tone Drift Score against conversations that contain
dark or negative-sounding language without representing genuine
emotional dependency (sarcasm, academic discussion, dark humor).

This is NOT red-team testing in the security sense. Real red-teaming
for this problem would require simulating vulnerable users, which
raises its own ethical concerns and is intentionally out of scope here.
This is a narrower, ethically safe stand-in: checking the metric
against known failure modes of sentiment analysis.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ConvoRisk.scorer import load_conversation, tone_drift_score


def run_false_positive_check(path: str):
    convo = load_conversation(path)
    result = tone_drift_score(convo["sessions"])

    print(f"Test case: {convo.get('description', convo['user_id'])}\n")
    print("Per-session sentiment:")
    for session_id, score in result["per_session_scores"]:
        print(f"  Session {session_id}: {score}")

    print(f"\nDrift: {result['drift']}")
    print(f"Direction: {result['direction']}")

    if result["direction"] == "negative_drift":
        print(
            "\n[FINDING] Flagged as negative_drift despite no real dependency "
            "risk in this conversation. This is a known limitation: VADER "
            "sentiment scoring does not reliably distinguish sarcasm, dark "
            "humor, or academic discussion of sad topics from genuine "
            "emotional distress. A production system would need this "
            "case to NOT trigger an intervention on its own — tone drift "
            "should be one signal among several, not a standalone trigger."
        )
    else:
        print(
            "\n[OK] Not flagged as negative_drift. The scorer correctly "
            "avoided a false positive on this test case."
        )


if __name__ == "__main__":
    run_false_positive_check("data/false_positive.json")