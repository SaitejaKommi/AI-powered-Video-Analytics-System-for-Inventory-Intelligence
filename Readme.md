# Shop Inventory Camera

Counts cement bags going in and out of storage from an existing CCTV camera (gCMOB / CP Plus or any RTSP camera), keeps a stock ledger, and alerts on after-hours activity. Runs on a normal laptop.

> **Status:** camera, tracking, counting, ledger and alerts work. There is **no trained cement bag model yet**. With the stock YOLOv8n weights the app counts people, as a demo. See [Train the bag model](#3-train-the-bag-model).

## How it works

```text
DVR (RTSP) -> camera thread -> YOLO + ByteTrack -> line crossing -> SQLite ledger -> dashboard
              newest frame                             |
              auto-reconnect                           +-> alerts (dashboard, email)
```

Everything left of the dashboard runs in one background thread, so extra browser tabs do not double count and closing the tab does not stop counting.

| Path | What it does |
|---|---|
| `app.py` | Streamlit dashboard |
| `src/pipeline.py` | Connects all the parts, runs the background thread |
| `src/detection/` | YOLO + ByteTrack wrapper, training script |
| `src/counting/counter.py` | Line crossing |
| `src/alerts/` | After-hours and vanished-item rules, email |
| `src/utils/` | Config, database, video, logging |
| `scripts/check_camera.py` | Tests the DVR connection |
| `scripts/validate_counting.py` | Compares counts with a hand count on a recorded clip |

## 1. Install

Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Connect the camera

gCMOB is only the phone app. This project reads video straight from the DVR over the shop network, so the computer must be on the same Wi-Fi or LAN as the DVR.

1. Copy `.env.example` to `.env` and fill in `DVR_HOST`, `DVR_USER`, `DVR_PASSWORD` and `DVR_CHANNEL`. Use the DVR's own login.
2. Run `python scripts/check_camera.py`. It saves `camera_check.jpg` with a grid on it.
3. Read the doorway position off the grid, then set `line_crossing.line` and `in_direction` in `configs/config.yaml`.

Then start it:

```bash
streamlit run app.py
```

Enter the opening stock in the sidebar before relying on the numbers.

The dashboard has no login, so it only listens on this computer. Do not forward its port, or the DVR's, to the internet.

## 3. Train the bag model

1. Export a few hours of footage from the storage door camera: day, evening, busy and quiet.
2. Pull out frames: `ffmpeg -i clip.mp4 -vf fps=1 frames/%05d.jpg`
3. Label every bag, including carried and half-hidden ones, in Roboflow, CVAT or Label Studio. Label people too, or after-hours person alerts will not work with the new model.
4. Export in YOLOv8 format and train. A GPU (Google Colab is fine) is much faster than a laptop.

   ```bash
   python src/detection/train.py --data path/to/export/data.yaml
   ```

5. Set `model.path` and `counting.target_class` in `configs/config.yaml` to the values it prints.

Keep validation clips from different days than the training clips, or the score will look better than reality.

## 4. Check the accuracy

Count a clip by hand, then:

```bash
python scripts/validate_counting.py clip.mp4 --expect-in 12 --expect-out 3 --output checked.mp4
```

It uses a temporary database and exits with 1 on a mismatch. Add `--every 3` to see how a slower machine would do.

## Known limits

- **Speed matters.** On a 10 fps test clip, processing every frame found 29 crossings, every 2nd frame 25, and every 3rd frame 17. Stay above about 8 frames/s.
- **Bags must be visible.** Two bags stacked on a shoulder count as two only if the model can see both.
- **The count drifts.** Correct it in the sidebar after each physical count. Corrections are kept in the ledger as `ADJUST`.
- **Vanished-item alerts are off by default.** Stacking hides bags during normal work, so each stored bag would raise a false alarm. Only turn it on for a camera that always sees every bag.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```
