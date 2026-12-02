"""Image modality: facial emotion from a photo or live webcam (EmotionAI model).

Keras EfficientNet-B0 / CNN trained on FER-2013 + Oheix (see models/face/model_info.json).
Pipeline (unchanged from EmotionAI predict.py): EXIF-aware load -> Haar face
detection -> square crop with margin -> grayscale (+CLAHE if trained with it)
-> 48x48 -> prediction averaged with its mirror image -> temperature
calibration -> Grad-CAM explanation.
"""
from __future__ import annotations

import json
import os
import tempfile
import uuid
import zipfile

import numpy as np

from config import EXPLAIN_DIR, FACE_DIR
from core.emotion import emotion_risk, negative_affect, to_canonical
from modules.base import BaseModule

MODEL_PATH = FACE_DIR / "best_facial_emotion_model.keras"
INFO_PATH = FACE_DIR / "model_info.json"

DEFAULT_INFO = {
    "classes": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
    "input_size": 48, "use_clahe": True, "face_margin": 0.20,
    "temperature": 1.0, "gradcam_layer": None, "architecture": "CNN",
}


def _strip_keys(obj, keys):
    if isinstance(obj, dict):
        return {k: _strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_strip_keys(v, keys) for v in obj]
    return obj


class FaceModule(BaseModule):
    key = "face"
    title = "Face model (Keras CNN, FER-2013)"
    packages = ("tensorflow", "cv2", "PIL")

    def missing_files(self):
        return [] if MODEL_PATH.exists() else ["models/face/best_facial_emotion_model.keras"]

    # ------------------------------------------------------------------
    def _load(self):
        import cv2
        import tensorflow as tf

        info = dict(DEFAULT_INFO)
        if INFO_PATH.exists():
            info.update(json.loads(INFO_PATH.read_text(encoding="utf-8")))
        self.info = info
        self.emotions = list(info["classes"])
        self.input_size = int(info["input_size"])
        self.temperature = float(info.get("temperature") or 1.0)
        self.face_margin = float(info.get("face_margin", 0.10))
        self.use_clahe = bool(info.get("use_clahe", False))

        self.tf = tf
        self.cv2 = cv2
        self.model = self._load_model_compat(tf, str(MODEL_PATH))
        _ = self.model(np.zeros((1, self.input_size, self.input_size, 1), np.float32), training=False)

        cdir = cv2.data.haarcascades
        self.detectors = [
            cv2.CascadeClassifier(os.path.join(cdir, "haarcascade_frontalface_default.xml")),
            cv2.CascadeClassifier(os.path.join(cdir, "haarcascade_frontalface_alt2.xml")),
        ]
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.gradcam_layer = self._find_gradcam_layer()
        self.gradcam_model = None
        if self.gradcam_layer is not None:
            try:
                self.gradcam_model = tf.keras.models.Model(
                    inputs=self.model.inputs,
                    outputs=[self.gradcam_layer.output, self.model.output])
            except Exception as exc:  # noqa: BLE001
                print(f"[face] Grad-CAM disabled: {exc}")

    @staticmethod
    def _load_model_compat(tf, path):
        """Load a .keras saved by a newer Keras (e.g. 3.13 on Kaggle) on an older one."""
        try:
            return tf.keras.models.load_model(path, compile=False)
        except (TypeError, ValueError) as error:
            if "Unrecognized keyword arguments" not in str(error):
                raise
            print("[face] model saved with a newer Keras - loading in compatibility mode")
        compat = os.path.join(tempfile.gettempdir(), "mindbridge_compat_face.keras")
        with zipfile.ZipFile(path) as src, zipfile.ZipFile(compat, "w", zipfile.ZIP_DEFLATED) as dst:
            for item in src.infolist():
                data = src.read(item.filename)
                if item.filename == "config.json":
                    data = json.dumps(_strip_keys(json.loads(data), {"quantization_config"})).encode()
                dst.writestr(item.filename, data)
        return tf.keras.models.load_model(compat, compile=False)

    def _find_gradcam_layer(self):
        name = self.info.get("gradcam_layer")
        if name:
            try:
                return self.model.get_layer(name)
            except ValueError:
                print(f"[face] Grad-CAM layer '{name}' not found, searching automatically")
        fallback = None
        for layer in reversed(self.model.layers):
            try:
                if len(layer.output.shape) != 4:
                    continue
            except Exception:  # noqa: BLE001
                continue
            cls = layer.__class__.__name__.lower()
            if "pool" in cls or "dropout" in cls:
                continue
            fallback = fallback or layer
            if "conv" in layer.name.lower() or "act" in layer.name.lower():
                return layer
        return fallback

    # ------------------------------------------------------------------
    def _load_image(self, path):
        from PIL import Image, ImageOps
        try:
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Could not open the image: {exc}") from exc
        arr = self.cv2.cvtColor(np.array(img), self.cv2.COLOR_RGB2BGR)
        if arr.size == 0:
            raise ValueError("The image is empty.")
        return arr

    def _detect(self, image):
        cv2 = self.cv2
        gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        h, w = gray.shape
        min_side = max(24, int(min(h, w) * 0.08))
        for det, nb in ((self.detectors[0], 5), (self.detectors[1], 4)):
            if det.empty():
                continue
            faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=nb,
                                         minSize=(min_side, min_side))
            if len(faces):
                return tuple(int(v) for v in max(faces, key=lambda b: b[2] * b[3]))
        if max(h, w) <= 128:          # tiny images are usually already-cropped faces
            return (0, 0, w, h)
        return None

    def _crop(self, image, box):
        x, y, w, h = box
        side = int(max(w, h) * (1 + 2 * self.face_margin))
        cx, cy = x + w / 2.0, y + h / 2.0
        x1, y1 = int(round(cx - side / 2.0)), int(round(cy - side / 2.0))
        x2, y2 = x1 + side, y1 + side
        ih, iw = image.shape[:2]
        pad = max(0, -x1, -y1, x2 - iw, y2 - ih)
        if pad:
            image = self.cv2.copyMakeBorder(image, pad, pad, pad, pad, self.cv2.BORDER_REPLICATE)
            x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
        return image[y1:y2, x1:x2]

    def _preprocess(self, face):
        gray = self.cv2.cvtColor(face, self.cv2.COLOR_BGR2GRAY)
        if self.use_clahe:
            gray = self.clahe.apply(gray)
        gray = self.cv2.resize(gray, (self.input_size, self.input_size), interpolation=self.cv2.INTER_AREA)
        return (gray.astype(np.float32) / 255.0)[None, ..., None]

    def _classify(self, x):
        batch = np.concatenate([x, x[:, :, ::-1, :]], axis=0)        # face + mirror
        probs = np.asarray(self.model(batch, training=False)).mean(axis=0)
        if abs(self.temperature - 1.0) > 1e-3:
            logits = np.log(np.clip(probs, 1e-8, 1.0)) / self.temperature
            probs = np.exp(logits - logits.max())
        return probs / probs.sum()

    def _gradcam(self, face, x, idx):
        if self.gradcam_model is None:
            return None
        tf, cv2 = self.tf, self.cv2
        try:
            t = tf.convert_to_tensor(x, dtype=tf.float32)
            with tf.GradientTape() as tape:
                conv, preds = self.gradcam_model(t, training=False)
                score = preds[:, idx]
            grads = tape.gradient(score, conv)
            if grads is None:
                return None
            weights = tf.reduce_mean(grads, axis=(0, 1, 2))
            heat = tf.maximum(tf.reduce_sum(conv[0] * weights, axis=-1), 0).numpy()
            if heat.max() <= 1e-8:
                return None
            heat /= heat.max()
            disp = cv2.resize(face, (320, 320), interpolation=cv2.INTER_CUBIC)
            heat = cv2.GaussianBlur(cv2.resize(heat, (320, 320), interpolation=cv2.INTER_CUBIC), (0, 0), 6)
            heat = np.clip(heat / max(heat.max(), 1e-8), 0, 1)
            color = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
            return cv2.addWeighted(disp, 0.58, color, 0.42, 0)
        except Exception as exc:  # noqa: BLE001
            print(f"[face] Grad-CAM warning: {exc}")
            return None

    def _save(self, img, stem, suffix):
        if img is None:
            return None
        name = f"{stem}_{suffix}.jpg"
        return f"uploads/explainability/{name}" if self.cv2.imwrite(str(EXPLAIN_DIR / name), img) else None

    # ------------------------------------------------------------------
    def analyze(self, image_path: str, explain: bool = True) -> dict:
        self.ensure_loaded()
        with self._lock:
            image = self._load_image(image_path)
            box = self._detect(image)
            if box is None:
                return {"success": False,
                        "message": "No clear face was found. Use a clear, front-facing, well-lit face."}
            face = self._crop(image, box)
            if face.size == 0:
                return {"success": False, "message": "The detected face region is empty."}
            x = self._preprocess(face)
            probs = self._classify(x)
            idx = int(np.argmax(probs))
            heat = self._gradcam(face, x, idx) if explain else None

        raw = {e: float(probs[i]) for i, e in enumerate(self.emotions)}
        p = to_canonical(raw)
        emotion = max(p, key=p.get)
        conf = p[emotion]
        result = {
            "success": True, "modality": "face",
            "emotion": emotion, "confidence": conf, "probs": p,
            "top3": sorted(p.items(), key=lambda kv: kv[1], reverse=True)[:3],
            "face_box": {"x": box[0], "y": box[1], "width": box[2], "height": box[3]},
            "negative_affect": negative_affect(p),
            "risk": emotion_risk(p),
            "reliability": conf,
            "summary": f"photo: {emotion} ({conf * 100:.0f}%)",
        }
        if explain:
            stem = uuid.uuid4().hex
            result["gradcam_url"] = self._save(heat, stem, "gradcam")
            result["face_url"] = self._save(
                self.cv2.resize(face, (320, 320), interpolation=self.cv2.INTER_AREA), stem, "face")
            result["gradcam_layer"] = self.gradcam_layer.name if self.gradcam_layer is not None else None
        return result

    def model_summary(self) -> dict:
        info = dict(DEFAULT_INFO)
        if INFO_PATH.exists():
            info.update(json.loads(INFO_PATH.read_text(encoding="utf-8")))
        keys = ("architecture", "test_accuracy", "test_accuracy_tta", "test_macro_f1",
                "val_accuracy", "per_class_recall", "datasets", "train_images", "test_images")
        return {k: info[k] for k in keys if k in info}
