"""Score-based multimodal fusion (Step 6-7 of the methodology).

Every modality returns
    risk         in [0, 1]   - its own risk estimate
    reliability  in [0, 1]   - how much that estimate should be trusted

Fusion is a reliability-weighted average of the available modalities:

    w_m      = BASE_WEIGHT_m * (0.5 + 0.5 * reliability_m)
    fused    = sum(w_m * risk_m) / sum(w_m)

Then safety rules are applied ON TOP of the average, because an average can
hide a single alarming signal:

  * any sentence classified "Suicidal" by the text model  -> High + crisis
  * DASS-21 depression Severe / Extremely Severe           -> at least Moderate

Face photo, live camera and video are all facial-expression evidence, so they
are first merged into one "visual" modality - otherwise the same face would
be counted up to three times.
"""
from __future__ import annotations

from datetime import datetime

BASE_WEIGHTS = {"text": 0.35, "questionnaire": 0.25, "voice": 0.20, "visual": 0.20}
LABELS = {
    "text": "Text (NLP)",
    "questionnaire": "DASS-21 Questionnaire",
    "voice": "Voice (Speech Emotion)",
    "visual": "Face / Video (Facial Expression)",
}
VISUAL_SOURCES = ("face_image", "face_live", "video")

LOW_BELOW = 0.35
HIGH_FROM = 0.60


def level_for(score: float) -> str:
    if score >= HIGH_FROM:
        return "High"
    if score >= LOW_BELOW:
        return "Moderate"
    return "Low"


_ORDER = {"Low": 0, "Moderate": 1, "High": 2}


def _raise_to(level: str, minimum: str) -> str:
    return level if _ORDER[level] >= _ORDER[minimum] else minimum


def _merge_visual(results: dict):
    parts = [(k, results[k]) for k in VISUAL_SOURCES if k in results]
    if not parts:
        return None
    w = [max(0.05, float(r.get("reliability", 0.5))) for _, r in parts]
    risk = sum(wi * float(r["risk"]) for wi, (_, r) in zip(w, parts)) / sum(w)
    rel = max(float(r.get("reliability", 0.5)) for _, r in parts)
    return {
        "risk": risk,
        "reliability": rel,
        "sources": [k for k, _ in parts],
        "summary": "; ".join(r.get("summary", "") for _, r in parts if r.get("summary")),
    }


def fuse(results: dict) -> dict:
    """results: {modality_key: module_result_dict}. Returns the fused report."""
    entries = {}
    if "text" in results:
        entries["text"] = results["text"]
    if "questionnaire" in results:
        entries["questionnaire"] = results["questionnaire"]
    if "voice" in results:
        entries["voice"] = results["voice"]
    visual = _merge_visual(results)
    if visual:
        entries["visual"] = visual

    if not entries:
        return {"available": False, "modalities_used": 0,
                "message": "No assessment has been completed yet."}

    rows, wsum, wrisk = [], 0.0, 0.0
    for key, r in entries.items():
        risk = float(r["risk"])
        rel = float(r.get("reliability", 0.5))
        w = BASE_WEIGHTS[key] * (0.5 + 0.5 * rel)
        rows.append({"key": key, "label": LABELS[key], "risk": risk,
                     "reliability": rel, "weight": w,
                     "level": level_for(risk), "summary": r.get("summary", "")})
        wsum += w
        wrisk += w * risk
    fused = wrisk / wsum

    for row in rows:
        row["weight_share"] = row["weight"] / wsum
        row["contribution"] = (row["weight"] * row["risk"] / wrisk) if wrisk > 0 else 0.0
    rows.sort(key=lambda r: r["contribution"], reverse=True)

    level = level_for(fused)
    reasons = []

    crisis = bool(results.get("text", {}).get("crisis"))
    if crisis:
        level = "High"
        reasons.append("The text contains sentences classified as suicidal. "
                       "This always raises the result to High, whatever the other inputs show.")

    q = results.get("questionnaire")
    if q:
        dep = q.get("scores", {}).get("depression", {}).get("severity")
        if dep in ("Severe", "Extremely Severe"):
            new = _raise_to(level, "Moderate")
            if new != level:
                reasons.append(f"DASS-21 depression is {dep}, so the result is at least Moderate.")
            level = new

    risks = [r["risk"] for r in rows]
    disagreement = (max(risks) - min(risks)) if len(risks) > 1 else 0.0

    classification = ("Possible suicidal tendency - needs human follow-up"
                      if crisis else "No suicidal indication in the inputs given")

    return {
        "available": True,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "fused_score": round(fused, 4),
        "level": level,
        "crisis": crisis,
        "classification": classification,
        "modalities_used": len(rows),
        "modalities_total": len(BASE_WEIGHTS),
        "partial": len(rows) < 2,
        "modalities": rows,
        "override_reasons": reasons,
        "disagreement": round(disagreement, 4),
        "modalities_disagree": disagreement >= 0.4,
        "thresholds": {"low_below": LOW_BELOW, "high_from": HIGH_FROM},
        "guidance": guidance(level, crisis),
    }


def guidance(level: str, crisis: bool) -> list[str]:
    if crisis:
        return [
            "Please talk to someone right now - a trusted person or a helpline listed below.",
            "If there is immediate danger, call 112 or go to the nearest hospital emergency department.",
            "Do not stay alone; remove anything you could use to hurt yourself.",
            "A mental-health professional should review this result as soon as possible.",
        ]
    if level == "High":
        return [
            "Book an appointment with a counsellor, psychologist or psychiatrist this week.",
            "Tell one trusted person how you have been feeling.",
            "Tele-MANAS (14416) offers free, confidential support 24x7.",
            "Keep basic routines: sleep, meals, a short walk outside each day.",
        ]
    if level == "Moderate":
        return [
            "Consider speaking with a college counsellor or a mental-health professional.",
            "Try structured relaxation: box breathing (4-4-4-4) or a 10-minute walk.",
            "Reduce screen time before bed and protect 7-8 hours of sleep.",
            "Re-take this assessment in one to two weeks to see how things change.",
        ]
    return [
        "No elevated risk pattern was found in the inputs you gave.",
        "Keep up the habits that help you: sleep, movement, time with people you like.",
        "If things change, you can repeat the assessment at any time.",
    ]
