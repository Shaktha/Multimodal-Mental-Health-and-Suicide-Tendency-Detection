"""Voice modality: speech emotion recognition (wav2vec2 / WavLM models from ser.py).

Every folder models/voice/ser_model_run*/ that contains model.pt is loaded;
their probabilities are averaged (same as app_w2v.py / `ser.py test`).

    config.json  {"seconds": 6, "backbone": "microsoft/wavlm-large", "head": ...}
    head == "mean" or no config.json -> Net  (wav2vec2-base, mean pooling)
    otherwise                        -> Net2 (learned layer mix + mean/std pooling)

Preprocessing is identical to training: 16 kHz mono, trim silence (25 dB),
centre-crop or wrap-pad to the clip length, zero-mean / unit-variance.
The pretrained backbone is downloaded from Hugging Face on the first run.
"""
from __future__ import annotations

import io
import json

import numpy as np

from config import VOICE_DIR
from core.emotion import emotion_risk, negative_affect, to_canonical
from modules.base import BaseModule

SR = 16000
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def run_dirs():
    return sorted(d for d in VOICE_DIR.glob("ser_model_run*") if (d / "model.pt").exists())


class VoiceModule(BaseModule):
    key = "voice"
    title = "Voice model (wav2vec2 / WavLM)"
    packages = ("torch", "transformers", "librosa", "soundfile")

    def missing_files(self):
        return [] if run_dirs() else ["models/voice/ser_model_run*/model.pt"]

    def _load(self):
        import torch
        import torch.nn as nn
        from transformers import AutoModel, Wav2Vec2Model

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base", layerdrop=0.0)
                self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(768, 256), nn.ReLU(),
                                          nn.Dropout(0.2), nn.Linear(256, len(EMOTIONS)))

            def forward(self, x):
                return self.head(self.w(x).last_hidden_state.mean(dim=1))

        class Net2(nn.Module):
            def __init__(self, backbone):
                super().__init__()
                self.w = AutoModel.from_pretrained(backbone, layerdrop=0.0)
                d = self.w.config.hidden_size
                n = self.w.config.num_hidden_layers + 1
                self.lw = nn.Parameter(torch.zeros(n))
                self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * d, 256), nn.ReLU(),
                                          nn.Dropout(0.2), nn.Linear(256, len(EMOTIONS)))

            def forward(self, x):
                hs = torch.stack(self.w(x, output_hidden_states=True).hidden_states, dim=0)
                w = torch.softmax(self.lw, dim=0).view(-1, 1, 1, 1).to(hs.dtype)
                h = (hs * w).sum(0)
                return self.head(torch.cat([h.mean(1), h.std(1)], dim=-1))

        self.models = []
        for d in run_dirs():
            seconds, cfg = 4, {}
            if (d / "config.json").exists():
                cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
                seconds = int(cfg.get("seconds", 4))
            net = Net() if (not cfg or cfg.get("head") == "mean") else Net2(cfg["backbone"])
            net.load_state_dict(torch.load(d / "model.pt", map_location=self.device))
            net.to(self.device).eval()
            labels = EMOTIONS
            if (d / "labels.json").exists():
                labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
            self.models.append({"name": d.name, "net": net, "maxlen": seconds * SR, "labels": labels,
                                "backbone": cfg.get("backbone", "facebook/wav2vec2-base")})
            print(f"[voice] loaded {d.name} ({cfg.get('backbone', 'wav2vec2-base')}, {seconds}s clips)")

    # ------------------------------------------------------------------
    @staticmethod
    def _prep(y, maxlen):
        import librosa
        y2, _ = librosa.effects.trim(y, top_db=25)
        if len(y2) >= SR // 2:
            y = y2
        if len(y) > maxlen:
            s = (len(y) - maxlen) // 2
            y = y[s:s + maxlen]
        elif len(y) < maxlen:
            y = np.pad(y, (0, maxlen - len(y)), mode="wrap")
        return ((y - y.mean()) / (y.std() + 1e-7)).astype(np.float32)

    @staticmethod
    def _read(data: bytes, filename: str = ""):
        import librosa
        import soundfile as sf
        try:
            y, sr = sf.read(io.BytesIO(data), always_2d=False)
        except Exception:  # noqa: BLE001  - mp3 / m4a etc.
            import os
            import tempfile
            suffix = os.path.splitext(filename)[1] or ".audio"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(data)
                path = tmp.name
            try:
                y, sr = librosa.load(path, sr=None, mono=True)
            except Exception as exc:  # noqa: BLE001
                raise ValueError("This audio format could not be read. Use WAV or record in the browser.") from exc
            finally:
                os.remove(path)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        return y

    def analyze(self, data: bytes, filename: str = "recording.wav") -> dict:
        self.ensure_loaded()
        y = self._read(data, filename)
        if len(y) < SR // 2 or float(np.abs(y).max() if len(y) else 0) < 1e-4:
            raise ValueError("The recording is too short or silent. Speak for 3-6 seconds and try again.")
        torch = self.torch
        probs, per_model = [], []
        with self._lock, torch.no_grad():
            for m in self.models:
                x = torch.from_numpy(self._prep(y, m["maxlen"]))[None].to(self.device)
                p = torch.softmax(m["net"](x), dim=1)[0].cpu().numpy()
                pc = to_canonical({m["labels"][i]: float(p[i]) for i in range(len(p))})
                probs.append([pc[e] for e in EMOTIONS])
                per_model.append({"name": m["name"], "backbone": m["backbone"],
                                  "prediction": max(pc, key=pc.get)})
        p = dict(zip(EMOTIONS, np.mean(probs, axis=0).tolist()))
        e = max(p, key=p.get)
        return {
            "success": True, "modality": "voice",
            "emotion": e, "confidence": p[e], "probs": p,
            "duration_s": round(len(y) / SR, 2),
            "models": per_model,
            "negative_affect": negative_affect(p),
            "risk": emotion_risk(p),
            "reliability": float(p[e]),
            "summary": f"voice: {e} ({p[e] * 100:.0f}%)",
        }
