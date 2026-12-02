"""Text modality: TF-IDF + Logistic Regression (InnerVoice model).

Classes: Non-Stress, Stress, Depression, Suicidal.

Changes from the original InnerVoice app:
  * Sentences are split on . ! ? and blank lines only. Single line breaks
    (pasted PDFs, wrapped text) no longer cut a sentence in half.
  * The overall result never hides a Suicidal sentence: any sentence
    classified Suicidal sets `crisis`, which the fusion step always honours.
    (Before, a 2-2 tie between Depression and Suicidal reported Depression.)
  * Word explanations are computed exactly from the linear model
    (coefficient x TF-IDF value), so no LIME sampling is needed and the
    result is deterministic. LIME is used instead if installed and
    USE_LIME = True.
"""
from __future__ import annotations

import pickle
import re
import warnings

import numpy as np

from config import TEXT_DIR
from modules.base import BaseModule

LABELS = ["Non-Stress", "Stress", "Depression", "Suicidal"]
SEVERITY = {"Non-Stress": 0.0, "Stress": 0.4, "Depression": 0.7, "Suicidal": 1.0}
COLORS = {"Non-Stress": "#22c55e", "Stress": "#f59e0b", "Depression": "#818cf8", "Suicidal": "#ef4444"}
ICONS = {"Non-Stress": "😊", "Stress": "😰", "Depression": "😔", "Suicidal": "🆘"}
USE_LIME = False
MAX_SENTENCES = 200

CONCLUSIONS = {
    "Non-Stress": "Your text reflects a calm and balanced state of mind.",
    "Stress": "Your text shows signs of elevated stress. Your mind may be carrying a heavy load right now.",
    "Depression": "Your text shows patterns associated with emotional low points. "
                  "These feelings are valid and you are not alone.",
    "Suicidal": "Your text contains deeply concerning patterns. Please speak to someone "
                "you trust or a helpline right now. You matter and help is available.",
}
TIPS = {
    "Non-Stress": ["Keep your routine balanced", "Protect your sleep schedule"],
    "Stress": ["Try box breathing: 4s in, 4s hold, 4s out, 4s hold",
               "Take a 10-minute break from screens", "A short walk can reset your mind"],
    "Depression": ["Talk to one trusted person today", "Step outside, even for 5 minutes",
                   "Write down one thing you felt today"],
    "Suicidal": ["Call Tele-MANAS 14416 (free, 24x7) or iCall 9152987821",
                 "Tell someone near you how you feel", "If in danger, call 112"],
}


def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"http\S+", " ", text.replace("\r", ""))
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s*\n\s*", " ", para).strip()
        for s in re.split(r"[.!?…]+(?:\s+|$)|[;]\s+", para):
            s = s.strip(" \t-•*\"'“”")
            if len(s) > 5 and len(s.split()) >= 2:
                out.append(s)
    return out[:MAX_SENTENCES]


class TextModule(BaseModule):
    key = "text"
    title = "Text model (TF-IDF + Logistic Regression)"
    packages = ("sklearn",)

    def missing_files(self):
        return [f"models/text/{n}" for n in ("model.pkl", "vectorizer.pkl")
                if not (TEXT_DIR / n).exists()]

    def _load(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(TEXT_DIR / "vectorizer.pkl", "rb") as f:
                self.vectorizer = pickle.load(f)
            with open(TEXT_DIR / "model.pkl", "rb") as f:
                self.model = pickle.load(f)
        self.classes = [str(c) for c in self.model.classes_]
        unknown = set(self.classes) - set(LABELS)
        if unknown:
            raise ValueError(f"text model has unexpected classes {unknown}")
        self.order = [self.classes.index(l) for l in LABELS]   # model column for each LABEL
        self.features = np.asarray(self.vectorizer.get_feature_names_out())
        coef = getattr(self.model, "coef_", None)
        # Contribution relative to the average class, so a word that is common
        # to all classes does not look important.
        self.rel_coef = (coef - coef.mean(axis=0, keepdims=True)) if coef is not None else None
        self.vocab_size = len(self.features)

    # ------------------------------------------------------------------
    def _proba(self, texts: list[str]) -> np.ndarray:
        X = self.vectorizer.transform([clean(t) for t in texts])
        if hasattr(self.model, "predict_proba"):
            p = self.model.predict_proba(X)
        else:
            s = self.model.decision_function(X)
            if s.ndim == 1:
                s = np.column_stack([-s, s])
            s = np.exp(s - s.max(axis=1, keepdims=True))
            p = s / s.sum(axis=1, keepdims=True)
        return p[:, self.order], X                                # columns in LABELS order

    def _explain(self, X_row, label: str) -> list[dict]:
        if self.rel_coef is None or X_row.nnz == 0:
            return []
        c = self.classes.index(label)
        idx, vals = X_row.indices, X_row.data
        contrib = vals * self.rel_coef[c, idx]
        order = np.argsort(-np.abs(contrib))[:8]
        out = []
        for j in order:
            w = float(contrib[j])
            if abs(w) < 0.01:
                continue
            out.append({"word": str(self.features[idx[j]]), "weight": round(w, 4),
                        "direction": "positive" if w > 0 else "negative"})
        return out

    def _explain_lime(self, sentence: str, label: str) -> list[dict]:
        from lime.lime_text import LimeTextExplainer
        exp = LimeTextExplainer(class_names=LABELS, random_state=42).explain_instance(
            sentence, lambda t: self._proba(list(t))[0], labels=[LABELS.index(label)],
            num_features=8, num_samples=800)
        return [{"word": w, "weight": round(float(v), 4),
                 "direction": "positive" if v > 0 else "negative"}
                for w, v in exp.as_list(label=LABELS.index(label)) if abs(v) >= 0.01]

    # ------------------------------------------------------------------
    def analyze(self, text: str) -> dict:
        self.ensure_loaded()
        sentences = split_sentences(text or "")
        if not sentences:
            raise ValueError("Please write at least one full sentence (a few words).")

        P, X = self._proba(sentences)
        rows = []
        for i, s in enumerate(sentences):
            p = P[i]
            k = int(np.argmax(p))
            label = LABELS[k]
            expl = (self._explain_lime(s, label) if USE_LIME else self._explain(X[i], label))
            rows.append({
                "text": s, "label": label, "confidence": float(p[k]),
                "probs": {LABELS[j]: float(p[j]) for j in range(len(LABELS))},
                "risk": float(sum(SEVERITY[LABELS[j]] * p[j] for j in range(len(LABELS)))),
                "color": COLORS[label], "icon": ICONS[label], "explanation": expl,
            })

        counts = {l: 0 for l in LABELS}
        for r in rows:
            counts[r["label"]] += 1
        n = len(rows)
        # Most frequent label; ties go to the MORE severe label.
        dominant = max(LABELS, key=lambda l: (counts[l], SEVERITY[l]))
        crisis = counts["Suicidal"] > 0
        overall = "Suicidal" if crisis else dominant

        mean_probs = P.mean(axis=0)
        risks = np.array([r["risk"] for r in rows])
        # Half average, half worst sentence: one alarming sentence among many
        # calm ones must still move the score.
        risk = float(0.5 * risks.mean() + 0.5 * risks.max())
        reliability = float(np.mean([r["confidence"] for r in rows]))
        if n < 3:
            reliability *= 0.8                                     # very little text

        distribution = [{"label": l, "count": counts[l], "percentage": round(100 * counts[l] / n, 1),
                         "color": COLORS[l], "icon": ICONS[l]} for l in LABELS if counts[l]]
        summary = (f"{n} sentence(s); dominant: {dominant}"
                   + (f"; {counts['Suicidal']} classified Suicidal" if crisis else ""))

        return {
            "modality": "text",
            "sentences": rows,
            "counts": counts,
            "distribution": distribution,
            "mean_probs": {LABELS[j]: float(mean_probs[j]) for j in range(len(LABELS))},
            "dominant": dominant,
            "overall_label": overall,
            "overall_color": COLORS[overall],
            "overall_icon": ICONS[overall],
            "conclusion": CONCLUSIONS[overall],
            "tips": TIPS[overall],
            "crisis": crisis,
            "risk": risk,
            "reliability": reliability,
            "summary": summary,
            "explainer": "LIME" if USE_LIME else "linear contribution (coefficient x TF-IDF)",
        }
