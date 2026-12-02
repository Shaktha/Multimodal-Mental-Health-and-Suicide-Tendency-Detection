"""Shared emotion vocabulary for the face, video and voice models.

The three emotion models were trained with different class names
(angry/anger, happy/happiness, fear/fearful ...). Everything is mapped to one
canonical set here so fusion and the UI never see the differences.
"""

CANONICAL = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

ALIASES = {
    "anger": "angry", "happiness": "happy", "sadness": "sad",
    "fearful": "fear", "surprised": "surprise", "calm": "neutral",
}

NEGATIVE = ("angry", "disgust", "fear", "sad")

# How strongly each expressed emotion contributes to the risk score (0-1).
# Sadness and fear are weighted highest because they are the expression
# patterns most associated with depressive and anxious states in the
# literature; anger and disgust are weighted lower; happiness contributes 0.
RISK_WEIGHTS = {
    "sad": 1.00, "fear": 0.85, "angry": 0.60, "disgust": 0.60,
    "neutral": 0.15, "surprise": 0.10, "happy": 0.00,
}

DISPLAY = {e: e.capitalize() for e in CANONICAL}
ICONS = {"angry": "😠", "disgust": "🤢", "fear": "😨", "happy": "😊",
         "neutral": "😐", "sad": "😢", "surprise": "😲"}


def canonical(name: str) -> str:
    n = str(name).strip().lower()
    return ALIASES.get(n, n)


def to_canonical(probs: dict) -> dict:
    """Map any label set onto CANONICAL and renormalise to sum to 1 (0-1 scale)."""
    out = {e: 0.0 for e in CANONICAL}
    for k, v in probs.items():
        c = canonical(k)
        if c in out:
            out[c] += float(v)
    total = sum(out.values())
    if total > 0:
        out = {k: v / total for k, v in out.items()}
    return out


def emotion_risk(probs: dict) -> float:
    """Weighted negative-expression score in [0, 1]."""
    p = to_canonical(probs)
    return float(min(1.0, sum(RISK_WEIGHTS[e] * p[e] for e in CANONICAL)))


def negative_affect(probs: dict) -> float:
    p = to_canonical(probs)
    return float(sum(p[e] for e in NEGATIVE))


def top_emotion(probs: dict):
    p = to_canonical(probs)
    e = max(p, key=p.get)
    return e, p[e]
