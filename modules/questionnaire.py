"""DASS-21 questionnaire: questions, scoring, severity bands (from the DASS-21 website)."""
from __future__ import annotations

import json
import secrets
from datetime import datetime

from config import QUESTIONNAIRE_DIR

QUESTIONS = [
    "I found it hard to wind down",
    "I was aware of dryness of my mouth",
    "I couldn't seem to experience any positive feeling at all",
    "I experienced breathing difficulty (e.g. excessively rapid breathing, breathlessness in the absence of physical exertion)",
    "I found it difficult to work up the initiative to do things",
    "I tended to over-react to situations",
    "I experienced trembling (e.g. in the hands)",
    "I felt that I was using a lot of nervous energy",
    "I was worried about situations in which I might panic and make a fool of myself",
    "I felt that I had nothing to look forward to",
    "I found myself getting agitated",
    "I found it difficult to relax",
    "I felt down-hearted and blue",
    "I was intolerant of anything that kept me from getting on with what I was doing",
    "I felt I was close to panic",
    "I was unable to become enthusiastic about anything",
    "I felt I wasn't worth much as a person",
    "I felt that I was rather touchy",
    "I was aware of the action of my heart in the absence of physical exertion (e.g. sense of heart rate increase, heart missing a beat)",
    "I felt scared without any good reason",
    "I felt that life was meaningless",
]

OPTIONS = [
    (0, "Did not apply to me at all"),
    (1, "Applied to me to some degree, or some of the time"),
    (2, "Applied to me to a considerable degree, or a good part of the time"),
    (3, "Applied to me very much, or most of the time"),
]

SUBSCALES = {
    "depression": [3, 5, 10, 13, 16, 17, 21],
    "anxiety": [2, 4, 7, 9, 15, 19, 20],
    "stress": [1, 6, 8, 11, 12, 14, 18],
}

# Upper limit (inclusive) of each band, doubled scores (DASS-42 equivalent)
BANDS = {
    "depression": [(9, "Normal"), (13, "Mild"), (20, "Moderate"), (27, "Severe")],
    "anxiety": [(7, "Normal"), (9, "Mild"), (14, "Moderate"), (19, "Severe")],
    "stress": [(14, "Normal"), (18, "Mild"), (25, "Moderate"), (33, "Severe")],
}
TOP_BAND = "Extremely Severe"
SEVERITY_LEVELS = ["Normal", "Mild", "Moderate", "Severe", "Extremely Severe"]


def severity(scale: str, score: int) -> str:
    for upper, label in BANDS[scale]:
        if score <= upper:
            return label
    return TOP_BAND


def score_answers(answers: list[int]) -> dict:
    if len(answers) != 21 or any(a not in (0, 1, 2, 3) for a in answers):
        raise ValueError("Expected 21 answers, each between 0 and 3")
    result = {}
    for scale, items in SUBSCALES.items():
        raw = sum(answers[i - 1] for i in items)
        score = raw * 2
        result[scale] = {"raw": raw, "score": score, "severity": severity(scale, score)}
    return result


class QuestionnaireModule:
    key = "questionnaire"
    title = "DASS-21 questionnaire"

    def status(self):
        return {"key": self.key, "title": self.title, "ready": True, "loaded": True,
                "missing_packages": [], "missing_files": [], "error": None}

    def analyze(self, answers: list[int], participant: str = "") -> dict:
        scores = score_answers(answers)
        level = {s: SEVERITY_LEVELS.index(v["severity"]) / 4 for s, v in scores.items()}
        risk = max(0.5 * level["depression"] + 0.25 * level["anxiety"] + 0.25 * level["stress"],
                   0.8 * level["depression"])
        record_file = self._save(participant, answers, scores)
        summary = ", ".join(f"{s.capitalize()} {v['severity']} ({v['score']})" for s, v in scores.items())
        return {
            "modality": "questionnaire",
            "answers": answers,
            "scores": scores,
            "normalised": level,
            "risk": float(risk),
            "reliability": 1.0,                   # validated instrument, self-reported
            "summary": summary,
            "record_file": record_file,
        }

    @staticmethod
    def _save(participant, answers, scores) -> str:
        now = datetime.now()
        name = f"analysis_{now:%Y%m%d_%H%M%S}_{secrets.token_hex(3)}.json"
        rec = {"submitted_at": now.isoformat(timespec="seconds"),
               "participant": participant or "anonymous", "answers": answers, "result": scores}
        with open(QUESTIONNAIRE_DIR / name, "x", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
        return name
