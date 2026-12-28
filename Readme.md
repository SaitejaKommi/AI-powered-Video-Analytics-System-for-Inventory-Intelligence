# Cement Godown Monitor

Shows a cement shop owner the stock of every brand, and whether the bags that left the godown match the bills. Uses the shop's existing CCTV camera (gCMOB / CP Plus or any RTSP camera) and runs on a normal laptop.

> **Status:** `configs/config.yaml` points to a trial bag model (`models/yolov8/cement_bag_trial.pt`, not in git) trained on 11 carried bags from one camera on one morning. On three unseen clips it counted 9 bags against a hand count of 8, and saw none of about 4 dragged bags. Do not rely on it for stock yet.

## Daily use

1. **Once:** under *Stock count*, add each brand and its bags (UltraTech 200, Sagar 29, ...).
2. **Every order or delivery:** under *Loading*, enter the name and bags per brand before anything moves, then press Finish at the end. If 10 are billed and an 11th goes out, an alert is raised straight away.
3. **Any time:** *Today* shows stock by brand, sales, each bill against the camera, and unexplained bags.
4. **Every week or so:** count the godown under *Stock count*. It shows which brand is short.

The brand comes from the bill; the camera only counts bags. So if 5 extra bags leave, the camera knows it was 5, and the next stock count shows which brand.

Whoever takes the money should enter the bill, not the worker who loads. The camera can only catch a difference from what was typed in.

## How it works

```text
DVR (RTSP) -> camera thread -> YOLO + ByteTrack -> line crossing -> compare with bill -> dashboard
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
| `src/alerts/` | Extra bags, no bill, camera offline, after hours; email |
| `src/utils/database.py` | Brand stock, bills, camera events |
| `src/utils/` | Config, video, logging |
| `scripts/check_camera.py` | Tests the DVR connection |
| `scripts/validate_counting.py` | Compares counts with a hand count on a recorded clip |

## 1. Install

Python 3.10 or newer. On Windows, double-click `setup.bat` once, then `start.bat` to run. Or by hand:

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

Set `OWNER_PIN` in `.env`. Without the PIN, workers can start and finish a loading but cannot change stock, cancel a bill or stop the camera.

### Viewing from outside the shop

The dashboard only listens on this computer, and viewing needs no login. Do not forward its port, or the DVR's, on the router. Use a private network such as Tailscale: install it on this computer and on the owner's phone, then run `tailscale serve --bg 8501` here.

The computer must stay on. Email alerts (`EMAIL_*` in `.env`) reach the owner without opening the dashboard.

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
- **The camera count drifts.** A missed bag looks the same as a stolen one, so treat a difference as a reason to check, not as proof. A stock count resets it.
- **One loading at a time.** Two customers loading through one door together cannot be told apart.
- **One door.** Bags leaving by a way this camera does not see are only found by a stock count.
- **Computer access.** Someone who can use this computer can close the app or delete its database. Keep it locked.
- **Vanished-item alerts are off by default.** Stacking hides bags during normal work, so each stored bag would raise a false alarm. Only turn it on for a camera that always sees every bag.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```
