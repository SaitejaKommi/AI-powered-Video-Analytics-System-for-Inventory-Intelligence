import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO

from src.utils.logger import logger


class DetectorTracker:
    """YOLO detection plus Ultralytics' built-in ByteTrack."""

    def __init__(self, model_path, target_class, tracking, img_size=640):
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(model_path)  # official weights download on first use
        self.names = self.model.names
        self.img_size = img_size

        ids = {name.lower(): i for i, name in self.names.items()}
        if target_class.lower() not in ids:
            known = ", ".join(list(self.names.values())[:10])
            raise ValueError(
                f"Model {Path(model_path).name} cannot detect '{target_class}'. It knows: {known}"
                f"{', ...' if len(ids) > 10 else ''}. Train a model or change counting.target_class.")
        self.target = self.names[ids[target_class.lower()]]
        # People are tracked too when the model knows them, for after-hours alerts.
        self.class_ids = sorted({ids[target_class.lower()]} | ({ids["person"]} if "person" in ids else set()))

        self.low_thresh = tracking["low_thresh"]
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump({
                "tracker_type": "bytetrack",
                "track_high_thresh": tracking["high_thresh"],
                "track_low_thresh": tracking["low_thresh"],
                "new_track_thresh": tracking["new_track_thresh"],
                "track_buffer": tracking["track_buffer"],
                "match_thresh": tracking["match_thresh"],
                "fuse_score": True,
            }, f)
        self.tracker_yaml = f.name
        logger.info(f"Model {Path(model_path).name} ready, counting '{self.target}'")

    def track(self, frame):
        """Returns [{"id", "label", "bbox", "confidence"}, ...]."""
        # conf must be as low as ByteTrack's second pass, or it never sees weak boxes.
        result = self.model.track(
            frame, persist=True, tracker=self.tracker_yaml, conf=self.low_thresh,
            classes=self.class_ids, imgsz=self.img_size, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        return [
            {"id": int(i), "label": self.names[int(c)], "bbox": box, "confidence": float(conf)}
            for i, c, box, conf in zip(
                boxes.id.tolist(), boxes.cls.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist())
        ]
