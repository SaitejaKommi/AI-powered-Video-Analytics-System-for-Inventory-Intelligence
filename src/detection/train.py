"""
Train a bag detector.

    python src/detection/train.py
    python src/detection/train.py --data path/to/roboflow_export/data.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml
from ultralytics import YOLO

from src.utils.config import load_config, resolve_path
from src.utils.logger import logger


def check_dataset(data_yaml):
    """The default dataset.yaml needs images in place. Other exports are checked by Ultralytics."""
    with open(data_yaml, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    root = Path(resolve_path(data.get("path", Path(data_yaml).parent)))
    for split in ("train", "val"):
        folder = root / data[split]
        if not folder.is_dir() or not any(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in folder.iterdir()):
            raise SystemExit(f"No {split} images in {folder}. Add labelled images first (see Readme.md).")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="dataset YAML, overrides training.data_yaml")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()

    cfg = load_config()["training"]
    data_yaml = str(Path(args.data).resolve()) if args.data else resolve_path(cfg["data_yaml"])
    if not args.data:
        check_dataset(data_yaml)

    base = Path(resolve_path(cfg["base_model"]))
    base.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(base))
    model.train(
        data=data_yaml, epochs=args.epochs or cfg["epochs"], batch=cfg["batch_size"], imgsz=cfg["img_size"],
        project=resolve_path(cfg["project_dir"]), name=cfg["name"], exist_ok=True)

    best = Path(model.trainer.best)
    logger.info(f"Done. In configs/config.yaml set model.path to: {best}")
    logger.info(f"and counting.target_class to one of: {', '.join(YOLO(str(best)).names.values())}")


if __name__ == "__main__":
    main()
