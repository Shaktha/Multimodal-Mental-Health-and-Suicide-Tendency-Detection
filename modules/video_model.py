"""Video modality: facial-expression analysis over time (FER+ ResNet-18 model).

Rebuilt from the video project's training and pipeline scripts
(train_improved.py, video_pipeline.py, verify_checkpoint.py):

    video -> frames sampled at 5 fps (by timestamp)
          -> MediaPipe BlazeFace short-range, largest face, min 48 px
          -> calibrated square crop (margin 1.15, upward offset 0.079)
          -> BT.601 grayscale 48x48 (INTER_AREA)            <- training format
          -> resize to the checkpoint's img_size (112), normalise with the
             checkpoint's OWN mean/std
          -> ResNet-18 (conv1 collapsed to 1 channel) -> softmax
          -> moving-average smoothing (1 s) -> segments, transitions, dominant

Checkpoint layout (written by train_improved.py):
    {"state_dict": ..., "config": {"class_names", "img_size", "norm_mean",
     "norm_std", ...}, "epoch": int, "val_metrics": {...}}
"""
from __future__ import annotations

import numpy as np

from config import (VIDEO_DIR, VIDEO_MAX_SECONDS, VIDEO_SMOOTHING_WINDOW,
                    VIDEO_TARGET_FPS)
from core.emotion import CANONICAL, canonical, emotion_risk, negative_affect, to_canonical
from modules.base import BaseModule

DETECTOR_PATH = VIDEO_DIR / "blaze_face_short_range.tflite"
CROP_MARGIN = 1.15
CROP_UPWARD_OFFSET = 0.079
MIN_FACE_PX = 48
MIN_DET_CONF = 0.5
FER_SIZE = 48


def find_checkpoint():
    for name in ("best_model.pt", "improved_resnet18.pt", "model.pt"):
        p = VIDEO_DIR / name
        if p.exists():
            return p
    found = sorted(VIDEO_DIR.glob("*.pt"))
    return found[0] if found else None


def square_crop(image, x0, y0, bw, bh, margin=CROP_MARGIN, offset=CROP_UPWARD_OFFSET):
    """Square crop: translate inside the frame first, edge-pad if needed (video_pipeline.py)."""
    import cv2
    H, W = image.shape[:2]
    side = margin * max(float(bw), float(bh))
    if side <= 0 or side > min(W, H):
        return None
    cx = x0 + bw / 2.0
    cy = y0 + bh / 2.0 - offset * side
    left, top = cx - side / 2.0, cy - side / 2.0
    left = min(max(left, 0.0), W - side)
    top = min(max(top, 0.0), H - side)
    x1, y1 = int(round(left)), int(round(top))
    s = int(round(side))
    x2, y2 = min(W, x1 + s), min(H, y1 + s)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    ph, pw = s - crop.shape[0], s - crop.shape[1]
    if ph > 0 or pw > 0:
        crop = cv2.copyMakeBorder(crop, 0, max(0, ph), 0, max(0, pw), cv2.BORDER_REPLICATE)
    return crop


def to_fer48(crop):
    import cv2
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)            # BT.601
    return cv2.resize(gray, (FER_SIZE, FER_SIZE), interpolation=cv2.INTER_AREA).astype(np.uint8)


class VideoModule(BaseModule):
    key = "video"
    title = "Video model (ResNet-18, FER+)"
    packages = ("torch", "torchvision", "cv2")

    def missing_files(self):
        return [] if find_checkpoint() else ["models/video/best_model.pt"]

    # ------------------------------------------------------------------
    def _load(self):
        import cv2
        import torch
        import torch.nn as nn
        from torchvision.models import resnet18

        self.cv2, self.torch = cv2, torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        path = find_checkpoint()
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict") or ckpt.get("model_state") or ckpt.get("model") or ckpt
        state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
                 for k, v in state.items()}
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}

        fc_keys = sorted(k for k in state if k.startswith("fc.") and k.endswith(".weight"))
        n_classes = int(state[fc_keys[-1]].shape[0])
        self.class_names = [str(c) for c in cfg.get(
            "class_names", ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear"])]
        if len(self.class_names) != n_classes:
            raise ValueError(f"checkpoint has {n_classes} outputs but {len(self.class_names)} class names")
        self.img_size = int(cfg.get("img_size", 112))
        self.mean = float(cfg.get("norm_mean", 0.5))
        self.std = float(cfg.get("norm_std", 0.25))

        net = resnet18(weights=None)
        in_ch = int(state["conv1.weight"].shape[1])
        net.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.in_ch = in_ch
        if "fc.weight" in state:
            net.fc = nn.Linear(net.fc.in_features, n_classes)
        else:                                  # e.g. Sequential(Dropout, Linear) -> fc.1.weight
            idx = int(fc_keys[-1].split(".")[1])
            layers = [nn.Dropout(0.0) for _ in range(idx)] + [nn.Linear(net.fc.in_features, n_classes)]
            net.fc = nn.Sequential(*layers)
        net.load_state_dict(state, strict=True)
        self.net = net.to(self.device).eval()
        self.meta = {"checkpoint": path.name, "epoch": ckpt.get("epoch"),
                     "val_metrics": {k: ckpt.get("val_metrics", {}).get(k)
                                     for k in ("accuracy", "balanced_accuracy", "macro_f1")},
                     "img_size": self.img_size, "class_names": self.class_names}

        self.detector = None
        self.detector_name = "OpenCV Haar cascade (fallback)"
        if DETECTOR_PATH.exists():
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision
                self.mp = __import__("mediapipe")
                self.detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(DETECTOR_PATH)),
                    running_mode=vision.RunningMode.IMAGE,
                    min_detection_confidence=MIN_DET_CONF))
                self.detector_name = "MediaPipe BlazeFace short-range"
            except Exception as exc:  # noqa: BLE001
                print(f"[video] BlazeFace unavailable ({exc}); using Haar cascade")
        if self.detector is None:
            import os
            self.haar = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades,
                                                           "haarcascade_frontalface_default.xml"))

    # ------------------------------------------------------------------
    def _detect(self, frame):
        """Largest face as (x, y, w, h, score) or None."""
        cv2 = self.cv2
        if self.detector is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                     data=np.ascontiguousarray(rgb)))
            dets = res.detections or []
            if not dets:
                return None, 0
            d = max(dets, key=lambda d: d.bounding_box.width * d.bounding_box.height)
            bb = d.bounding_box
            score = float(d.categories[0].score) if d.categories else 0.0
            return (bb.origin_x, bb.origin_y, bb.width, bb.height, score), len(dets)
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = self.haar.detectMultiScale(gray, 1.1, 5, minSize=(MIN_FACE_PX, MIN_FACE_PX))
        if not len(faces):
            return None, 0
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        return (int(x), int(y), int(w), int(h), 1.0), len(faces)

    def _predict(self, crops48: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        import torch.nn.functional as F
        out = []
        with torch.inference_mode():
            for i in range(0, len(crops48), 64):
                x = torch.from_numpy(np.stack(crops48[i:i + 64])).float().div_(255.0).unsqueeze(1)
                if x.shape[-1] != self.img_size:
                    x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear",
                                      align_corners=False, antialias=True)
                x = (x - self.mean) / self.std
                if self.in_ch == 3:
                    x = x.repeat(1, 3, 1, 1)
                out.append(torch.softmax(self.net(x.to(self.device)), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.class_names)))

    def _to_canon(self, p: np.ndarray) -> dict:
        return to_canonical({self.class_names[i]: float(p[i]) for i in range(len(p))})

    # ------------------------------------------------------------------
    def analyze_frame(self, frame_bgr) -> dict:
        """Single frame (used by the live camera when the video model is chosen)."""
        self.ensure_loaded()
        with self._lock:
            det, n = self._detect(frame_bgr)
            if det is None:
                return {"success": False, "message": "No clear face detected."}
            x, y, w, h, score = det
            if min(w, h) < MIN_FACE_PX:
                return {"success": False, "message": "Face too small - move closer to the camera."}
            crop = square_crop(frame_bgr, x, y, w, h)
            if crop is None:
                return {"success": False, "message": "Face is too close to the edge of the frame."}
            p = self._predict([to_fer48(crop)])[0]
        probs = self._to_canon(p)
        e = max(probs, key=probs.get)
        return {"success": True, "emotion": e, "confidence": probs[e], "probs": probs,
                "face_box": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
                "risk": emotion_risk(probs)}

    def analyze(self, video_path: str) -> dict:
        self.ensure_loaded()
        cv2 = self.cv2
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("The video could not be opened. Try an MP4 (H.264) file.")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if fps <= 0 or fps > 240:
            fps = 30.0
        duration = n_frames / fps if n_frames > 0 else 0.0
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        step = fps / VIDEO_TARGET_FPS
        max_frames = int(VIDEO_MAX_SECONDS * fps)
        next_pick, idx = 0.0, 0
        times, crops = [], []
        stats = {"sampled": 0, "no_face": 0, "too_small": 0, "edge": 0, "multi_face": 0}
        with self._lock:
            while idx < max_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx + 0.5 >= next_pick:
                    next_pick += step
                    stats["sampled"] += 1
                    det, n = self._detect(frame)
                    if det is None:
                        stats["no_face"] += 1
                    else:
                        if n > 1:
                            stats["multi_face"] += 1
                        x, y, w, h, _ = det
                        if min(w, h) < MIN_FACE_PX:
                            stats["too_small"] += 1
                        else:
                            crop = square_crop(frame, x, y, w, h)
                            if crop is None:
                                stats["edge"] += 1
                            else:
                                crops.append(to_fer48(crop))
                                times.append(idx / fps)
                idx += 1
            cap.release()
            if duration <= 0:
                duration = idx / fps

            if stats["sampled"] == 0:
                raise ValueError("No frames could be read from this video.")
            if not crops:
                return {"success": False, "modality": "video", "stats": stats,
                        "message": "No usable face was found in the video. Record a clear, "
                                   "front-facing, well-lit face at least 48 px tall."}
            P = self._predict(crops)

        # map columns to canonical order
        cols = [canonical(c) for c in self.class_names]
        Pc = np.zeros((len(P), len(CANONICAL)))
        for j, c in enumerate(cols):
            if c in CANONICAL:
                Pc[:, CANONICAL.index(c)] += P[:, j]
        Pc /= Pc.sum(axis=1, keepdims=True)

        k = max(1, VIDEO_SMOOTHING_WINDOW)
        kernel = np.ones(k) / k
        S = np.stack([np.convolve(np.pad(Pc[:, j], (k // 2, k - 1 - k // 2), mode="edge"),
                                  kernel, mode="valid") for j in range(Pc.shape[1])], axis=1)
        labels = S.argmax(axis=1)

        segments = []
        start = 0
        for i in range(1, len(labels) + 1):
            if i == len(labels) or labels[i] != labels[start]:
                segments.append({"emotion": CANONICAL[labels[start]],
                                 "start_s": round(times[start], 2),
                                 "end_s": round(times[i - 1] + 1.0 / VIDEO_TARGET_FPS, 2),
                                 "samples": i - start})
                start = i
        mean = S.mean(axis=0)
        dist = {CANONICAL[j]: float(mean[j]) for j in range(len(CANONICAL))}
        label_share = {CANONICAL[j]: float((labels == j).mean()) for j in range(len(CANONICAL))}
        dominant = max(dist, key=dist.get)
        conf = S.max(axis=1)

        stride = max(1, len(times) // 240)        # timeline for the chart, <= ~240 points
        timeline = [{"t": round(times[i], 2), **{CANONICAL[j]: round(float(S[i, j]), 4)
                                                 for j in range(len(CANONICAL))}}
                    for i in range(0, len(times), stride)]

        usable_rate = len(crops) / stats["sampled"]
        frame_risks = np.array([emotion_risk(dict(zip(CANONICAL, row))) for row in S])
        risk = float(0.7 * frame_risks.mean() + 0.3 * np.percentile(frame_risks, 90))
        reliability = float(min(1.0, conf.mean() * (0.5 + 0.5 * usable_rate)))

        return {
            "success": True, "modality": "video",
            "video": {"duration_s": round(duration, 2), "fps": round(fps, 2),
                      "width": width, "height": height},
            "stats": {**stats, "analysed": len(crops), "usable_rate": round(usable_rate, 3)},
            "dominant": dominant, "dominant_share": dist[dominant],
            "distribution": dist, "label_share": label_share,
            "segments": segments, "segment_count": len(segments),
            "transition_count": max(0, len(segments) - 1),
            "timeline": timeline,
            "confidence": {"mean": float(conf.mean()), "min": float(conf.min()), "max": float(conf.max())},
            "negative_affect": negative_affect(dist),
            "risk": risk, "reliability": reliability,
            "detector": self.detector_name, "model": self.meta,
            "summary": f"video: mostly {dominant} ({dist[dominant] * 100:.0f}%), "
                       f"{len(crops)} frames analysed",
        }
