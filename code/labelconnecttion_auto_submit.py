"""YOLO pig detector ML backend for Label Studio.

Run with Docker Compose, then connect Label Studio to:
    http://<model-server-ip>:9090
"""

import json
import logging
import math
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests
from ultralytics import YOLO

from label_studio_ml.api import _manager, init_app
from label_studio_ml.model import LabelStudioMLBase, ModelWrapper

try:
    from label_studio_tools.core.utils.io import get_local_path
except Exception:  # pragma: no cover - optional dependency fallback
    get_local_path = None


LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


MODEL_PATH = os.getenv("MODEL_PATH", "/app/YOLO26N100EpochOBB.pt")
LABEL_STUDIO_URL = os.getenv("LABEL_STUDIO_URL", "").rstrip("/")
LABEL_STUDIO_API_KEY = os.getenv("LABEL_STUDIO_API_KEY", "")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
IMG_SIZE = int(os.getenv("IMG_SIZE", "640"))
AUTO_SUBMIT = os.getenv("AUTO_SUBMIT", "true").lower() in ("1", "true", "yes", "on")
SKIP_ANNOTATED_TASKS = os.getenv("SKIP_ANNOTATED_TASKS", "true").lower() in ("1", "true", "yes", "on")

DEFAULT_LABEL_MAP = {0: "Pig"}


def load_label_map() -> Dict[int, str]:
    """Load class-id to Label Studio label mapping from env."""
    raw = os.getenv("LABEL_MAP_JSON")
    if not raw:
        return DEFAULT_LABEL_MAP

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid LABEL_MAP_JSON, using default labels: %s", exc)
        return DEFAULT_LABEL_MAP

    label_map: Dict[int, str] = {}
    for key, value in parsed.items():
        try:
            label_map[int(key)] = str(value)
        except (TypeError, ValueError):
            logger.warning("Skipping invalid label map entry: %r=%r", key, value)

    return label_map or DEFAULT_LABEL_MAP


LABEL_MAP = load_label_map()


def initialize_manager() -> None:
    """Ensure Label Studio ML manager has an initial ModelWrapper instance loaded."""
    try:
        if _manager and not getattr(_manager, "_current_model", None):
            model_instance = YOLOPigDetector(label_config=None, train_output=None)
            model_instance.setup()
            _manager._current_model = ModelWrapper(
                model=model_instance,
                model_version="INITIAL",
            )
            logger.info("Initialized Label Studio ML manager with initial YOLO model")
    except Exception:
        logger.exception("Failed to initialize Label Studio ML manager")


class YOLOPigDetector(LabelStudioMLBase):
    """Label Studio ML backend for YOLO rectangle predictions."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self.model_path = os.getenv("MODEL_PATH", MODEL_PATH)
        self.model = None
        self.model_version = Path(self.model_path).stem
        self.from_name = "label"
        self.to_name = "image"
        self.value_key = "image"

        self._load_label_interface_names()

        logger.info(
            "Label Studio config: from_name=%s to_name=%s value_key=%s",
            self.from_name,
            self.to_name,
            self.value_key,
        )

    def setup(self, **kwargs: Any) -> Dict[str, Any]:
        """Initialize the YOLO model before Label Studio sends prediction requests."""
        if self.model is None:
            self._load_model()
        return {"model_version": self.model_version}

    def _load_model(self) -> None:
        if not Path(self.model_path).exists():
            # If the model path does not exist but starts with '/app/models',
            # try translating it using MODEL_DIR or default local path.
            if self.model_path.startswith("/app/models"):
                model_dir = os.getenv("MODEL_DIR", r"D:\CountPIG\porkchop\code\YOLO26N100EpochOBB.pt")
                relative_path = self.model_path.replace("/app/models", "").lstrip("/")
                fallback_path = Path(model_dir) / relative_path
                if fallback_path.exists():
                    self.model_path = str(fallback_path)
                    logger.info("Host fallback: Resolved model path to %s", self.model_path)

        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"MODEL_PATH does not exist: {self.model_path}"
            )

        self.model = YOLO(self.model_path)
        self.model_version = Path(self.model_path).stem
        logger.info("Loaded YOLO model: %s", self.model_path)

    def _load_label_interface_names(self) -> None:
        """Find RectangleLabels and Image tag names from Label Studio config."""
        if not self.parsed_label_config:
            return

        for control_name, control_info in self.parsed_label_config.items():
            if control_info.get("type") != "RectangleLabels":
                continue

            self.from_name = control_name
            to_names = control_info.get("to_name") or ["image"]
            self.to_name = to_names[0]

            inputs = control_info.get("inputs") or []
            if inputs:
                self.value_key = inputs[0].get("value") or self.to_name
                self.value_key = self.value_key.lstrip("$")
            else:
                self.value_key = self.to_name
            return

    def predict(
        self,
        tasks: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        if self.model is None:
            self._load_model()

        predictions: List[Dict[str, Any]] = []

        for task in tasks:
            task_id = task.get("id")

            if AUTO_SUBMIT and SKIP_ANNOTATED_TASKS and task_id and self._task_has_annotations(task):
                logger.info("task_id=%s already has annotation(s); skipping auto-submit", task_id)
                predictions.append(self._empty_prediction())
                continue

            image_url = self._get_image_url(task)
            if not image_url:
                logger.warning("No image URL found for task_id=%s", task_id)
                predictions.append(self._empty_prediction())
                continue

            image_path: Optional[str] = None
            should_delete = False

            try:
                image_path, should_delete = self._resolve_image_path(image_url, task_id)
                logger.debug("task_id=%s resolved image_path=%s", task_id, image_path)

                yolo_results = self.model.predict(
                    image_path,
                    conf=CONFIDENCE_THRESHOLD,
                    imgsz=IMG_SIZE,
                    verbose=False,
                )

                if not yolo_results:
                    logger.warning("task_id=%s no YOLO result returned", task_id)
                    predictions.append(self._empty_prediction())
                    continue

                yolo_result = yolo_results[0]
                ls_results = self._yolo_to_ls_format(yolo_result)
                score = self._average_score(item["score"] for item in ls_results)

                if AUTO_SUBMIT and task_id and ls_results:
                    self._auto_submit_annotation(task_id, ls_results)

                predictions.append(
                    {
                        "result": ls_results,
                        "score": score,
                        "model_version": self.model_version,
                    }
                )
                logger.info(
                    "task_id=%s predicted %s boxes score=%.4f",
                    task_id,
                    len(ls_results),
                    score,
                )
            except Exception:
                logger.exception("Prediction failed for task_id=%s", task_id)
                predictions.append(self._empty_prediction())
            finally:
                if should_delete and image_path and os.path.exists(image_path):
                    os.unlink(image_path)

        return predictions

    def fit(self, event: str, data: Dict[str, Any], **kwargs: Any) -> Dict[str, str]:
        logger.info("fit() called for event=%s", event)
        return {"model_version": self.model_version}

    def _task_has_annotations(self, task: Dict[str, Any]) -> bool:
        """Return True when the task already contains a submitted annotation."""
        annotations = task.get("annotations")
        if isinstance(annotations, list) and annotations:
            return True

        task_id = task.get("id")
        if not task_id or not LABEL_STUDIO_URL:
            return False

        try:
            response = requests.get(
                f"{LABEL_STUDIO_URL}/api/tasks/{task_id}",
                headers=self._label_studio_headers(),
                timeout=30,
            )
            response.raise_for_status()
            task_data = response.json()
            annotations = task_data.get("annotations") or []
            return bool(annotations)
        except Exception:
            # Do not block prediction if the duplicate-check endpoint is unavailable.
            logger.exception("Could not check existing annotations for task_id=%s", task_id)
            return False

    def _auto_submit_annotation(
        self,
        task_id: Any,
        results: List[Dict[str, Any]],
    ) -> None:
        """Create a real Label Studio annotation so the task becomes completed."""
        if not LABEL_STUDIO_URL:
            raise ValueError("LABEL_STUDIO_URL is required for auto-submit")

        # Re-check immediately before POST to reduce accidental duplicates.
        if SKIP_ANNOTATED_TASKS and self._task_has_annotations({"id": task_id}):
            logger.info("task_id=%s was already annotated; auto-submit skipped", task_id)
            return

        url = f"{LABEL_STUDIO_URL}/api/tasks/{task_id}/annotations/"
        payload = {
            "result": results,
            "model_version": self.model_version,
        }

        response = requests.post(
            url,
            headers=self._label_studio_headers(),
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        logger.info(
            "task_id=%s auto-submitted annotation with %s regions",
            task_id,
            len(results),
        )

    def _get_image_url(self, task: Dict[str, Any]) -> str:
        data = task.get("data") or {}
        candidates = (
            self.value_key,
            self.to_name,
            "image",
            "img",
            "image_url",
            "image_src",
            "uri",
            "url",
            "src",
            "source",
        )

        for key in candidates:
            value = data.get(key)
            if isinstance(value, str) and value:
                return value
            if isinstance(value, dict):
                nested = self._extract_image_url(value)
                if nested:
                    return nested
            if isinstance(value, list):
                nested = self._extract_image_url(value)
                if nested:
                    return nested

        for value in data.values():
            if isinstance(value, str) and self._looks_like_image_source(value):
                return value
            if isinstance(value, dict):
                nested = self._extract_image_url(value)
                if nested:
                    return nested
            if isinstance(value, list):
                nested = self._extract_image_url(value)
                if nested:
                    return nested

        return ""

    def _extract_image_url(self, value: Any) -> str:
        if isinstance(value, str) and self._looks_like_image_source(value):
            return value
        if isinstance(value, dict):
            for nested_value in value.values():
                result = self._extract_image_url(nested_value)
                if result:
                    return result
        if isinstance(value, list):
            for item in value:
                result = self._extract_image_url(item)
                if result:
                    return result
        return ""

    def _resolve_image_path(self, image_url: str, task_id: Any) -> tuple[str, bool]:
        if get_local_path is not None:
            try:
                path = get_local_path(image_url, task_id=task_id)
                return path, False
            except Exception:
                logger.exception(
                    "get_local_path failed, falling back to direct download: %s",
                    image_url,
                )

        return self._download_image(image_url), True

    def _download_image(self, image_url: str) -> str:
        full_url = self._absolute_label_studio_url(image_url)
        headers = self._label_studio_headers()

        response = requests.get(full_url, headers=headers, stream=True, timeout=60)
        response.raise_for_status()

        suffix = Path(image_url.split("?", 1)[0]).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    tmp.write(chunk)
            return tmp.name

    def _absolute_label_studio_url(self, image_url: str) -> str:
        if image_url.startswith(("http://", "https://")):
            return image_url

        if not LABEL_STUDIO_URL:
            raise ValueError(
                "LABEL_STUDIO_URL is required for relative Label Studio file URLs"
            )

        if image_url.startswith(("s3://", "gs://", "azure-blob://")):
            return f"{LABEL_STUDIO_URL}/api/tasks/resolve-url?url={image_url}"

        return f"{LABEL_STUDIO_URL}/{image_url.lstrip('/')}"

    def _label_studio_headers(self) -> Dict[str, str]:
        if not LABEL_STUDIO_API_KEY:
            return {}

        return {"Authorization": f"Token {LABEL_STUDIO_API_KEY}"}

    def _yolo_to_ls_format(self, yolo_result: Any) -> List[Dict[str, Any]]:
        img_h, img_w = yolo_result.orig_shape
        results: List[Dict[str, Any]] = []

        # Check if the result contains OBB (Oriented Bounding Boxes) predictions
        if hasattr(yolo_result, "obb") and yolo_result.obb is not None and len(yolo_result.obb) > 0:
            for box in yolo_result.obb:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label_name = LABEL_MAP.get(class_id, f"class_{class_id}")

                # xywhr: [cx, cy, w, h, r_radians]
                cx, cy, w, h, r_rad = box.xywhr[0].tolist()

                # Compute top-left corner of the rotated box
                cos_r = math.cos(r_rad)
                sin_r = math.sin(r_rad)
                x_tl = cx - (w / 2.0) * cos_r + (h / 2.0) * sin_r
                y_tl = cy - (w / 2.0) * sin_r - (h / 2.0) * cos_r

                results.append(
                    {
                        "id": str(uuid.uuid4())[:8],
                        "type": "rectanglelabels",
                        "from_name": self.from_name,
                        "to_name": self.to_name,
                        "original_width": img_w,
                        "original_height": img_h,
                        "image_rotation": 0,
                        "value": {
                            "rotation": math.degrees(r_rad) % 360.0,
                            "x": self._percent(x_tl, img_w),
                            "y": self._percent(y_tl, img_h),
                            "width": self._percent(w, img_w),
                            "height": self._percent(h, img_h),
                            "rectanglelabels": [label_name],
                        },
                        "score": round(confidence, 4),
                    }
                )
        elif hasattr(yolo_result, "boxes") and yolo_result.boxes is not None:
            # Fallback: standard axis-aligned HBB boxes
            for box in yolo_result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label_name = LABEL_MAP.get(class_id, f"class_{class_id}")
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                results.append(
                    {
                        "id": str(uuid.uuid4())[:8],
                        "type": "rectanglelabels",
                        "from_name": self.from_name,
                        "to_name": self.to_name,
                        "original_width": img_w,
                        "original_height": img_h,
                        "image_rotation": 0,
                        "value": {
                            "rotation": 0,
                            "x": self._percent(x1, img_w),
                            "y": self._percent(y1, img_h),
                            "width": self._percent(x2 - x1, img_w),
                            "height": self._percent(y2 - y1, img_h),
                            "rectanglelabels": [label_name],
                        },
                        "score": round(confidence, 4),
                    }
                )

        return results

    @staticmethod
    def _percent(value: float, total: float) -> float:
        if total <= 0:
            return 0.0
        return round((float(value) / float(total)) * 100.0, 4)

    @staticmethod
    def _average_score(scores: Iterable[float]) -> float:
        values = list(scores)
        if not values:
            return 0.0
        return round(sum(values) / len(values), 4)

    @staticmethod
    def _looks_like_image_source(value: str) -> bool:
        lowered = value.lower()
        return lowered.startswith(
            ("http://", "https://", "/data/", "s3://", "gs://", "azure-blob://")
        ) or lowered.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))

    def _empty_prediction(self) -> Dict[str, Any]:
        return {
            "result": [],
            "score": 0.0,
            "model_version": self.model_version,
        }


if __name__ == "__main__":
    os.environ.setdefault("MODEL_PATH", MODEL_PATH)
    os.environ.setdefault("LOG_LEVEL", LOG_LEVEL)

    app = init_app(model_class=YOLOPigDetector)
    initialize_manager()

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "9090"))

    logger.info("Starting Label Studio ML backend on %s:%s", host, port)
    logger.info("Model path: %s", MODEL_PATH)
    logger.info("Label Studio URL: %s", LABEL_STUDIO_URL or "<not set>")

    app.run(host=host, port=port, debug=os.getenv("DEBUG", "false").lower() == "true")
