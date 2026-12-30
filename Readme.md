# Cement Godown Monitor

Shows a cement shop owner the stock of every brand, and whether the bags that left the godown match the bills. Uses the shop's existing CCTV camera (gCMOB / CP Plus or any RTSP camera) and runs on a normal laptop.

> **Status:** `configs/config.yaml` points to a trial bag model (`models/yolov8/cement_bag_trial.pt`, not in git) trained on 11 carried bags from one camera on one morning. On unseen clips it counted 8 bags against a hand count of 7, and saw none of about 4 dragged bags. Do not rely on it for stock yet.

## Daily use

1. **Once:** under *Stock*, add each brand and its bags (UltraTech 200, Sagar 29, ...), then tap each brand to set its low-stock limit. Under *Camera*, choose *Always*.
2. **Orders, either way:**
   - *With a bill first:* press *New order*, enter the name and bags per brand before anything moves, then *Finish order* at the end. If 10 are billed and an 11th goes out, an alert is raised straight away.
   - *Without a bill:* just load. The camera groups the bags into one order until there is a 5-minute pause (`counting.order_gap_minutes`). Then press *Add name* and enter who took it and which brands. Stock per brand changes at that point.
3. **Any time:** *Home* shows all bags in the shop, stock by brand, and what needs attention. *Orders* shows each order with its time range, and every bag's exact time.
4. **Closing time:** *Sales* shows the day's sale by brand. It is also emailed if `EMAIL_*` is set.
5. **If a number is wrong:** tap the brand and correct it. Every correction is kept under *Stock*.
6. **Every week or so:** count the whole godown under *Stock*. It shows which brand is short.

The brand comes from the bill or from the owner; the camera only counts bags. So if 5 extra bags leave, the camera knows it was 5, and the next stock count shows which brand.

A bill entered before loading is the stronger check. Naming a load afterwards mostly repeats what the camera saw. Whoever takes the money should do it, not the worker who loads.

The model rests while nothing moves (`video.rest_when_still`), so the camera can stay on day and night.

## How it works

```text
DVR (RTSP) -> camera thread -> YOLO + ByteTrack -> line crossing -> compare with bill -> dashboard
              newest frame                             |
              auto-reconnect                           +-> alerts (dashboard, email)
```

Everything left of the dashboard runs in one background thread, so extra browser tabs do not double count and closing the tab does not stop counting.

| Path | What it does |
|---|---|
| `run.py` | Starts `app.py` and keeps it running |
| `app.py` | The camera and the web page together |
| `src/web/` | The owner's web page (`static/`), its API and the login |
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
3. Start the dashboard, open *Camera*, turn it on and press *Move the red line*. Drag the line across the doorway and check which side is inside. The line is saved for that camera only, so set it again after changing `DVR_CHANNEL`. `line_crossing` in `configs/config.yaml` is only the starting position.

Then double-click `start.bat`, or run:

```bash
python scripts/set_login.py     # once: choose the email and password
python run.py                   # http://localhost:8501
```

There is one login, for the owner. It stays signed in for 180 days on each device. Run `set_login.py` again to change it, which signs out every device.

### Keeping it running

`run.py` starts the app again if it crashes, or if it freezes for about 3 minutes. It writes to `logs/app.log`. Bags that move while it is down are not counted.

On the shop computer:

1. Double-click `autostart.bat` and press Y. The dashboard then starts whenever someone signs in to Windows.
2. After a power cut the computer must also turn on by itself. Look for a setting like *Restore on AC power loss* in its BIOS, and set it to *On*. Many laptops do not have it.
3. Windows stays awake while the app runs, but closing a laptop's lid can still put it to sleep. Set *Lid close action* to *Do nothing* in the power options.

### On his phone

The dashboard only listens on this computer. Never forward its port, or the DVR's, on the router. Install Tailscale on this computer, sign in, then pick one:

| | Who can reach the login page | On the phone |
|---|---|---|
| `tailscale serve --bg 8501` | Only the owner's own devices | Needs the Tailscale app |
| `tailscale funnel --bg 8501` | Anyone who finds the link | Nothing to install |

With `funnel`, the password is the only lock, so make it long and use it nowhere else. Both print an `https://...ts.net` link. Open it on the phone, then *Add to Home screen* gives it an icon like an app.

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

- **Use the HD stream.** On two clips with 7 real bags, HD counted 8 and a 704x576 copy counted 11. Keep `DVR_SUBTYPE="0"`.
- **Speed matters.** On a 10 fps test clip, processing every frame found 29 crossings, every 2nd frame 25, and every 3rd frame 17. Stay above about 8 frames/s.
- **Bags must be visible.** Two bags stacked on a shoulder count as two only if the model can see both.
- **The camera count drifts.** A missed bag looks the same as a stolen one, so treat a difference as a reason to check, not as proof. A stock count resets it.
- **One loading at a time.** Two customers loading together cannot be told apart. Two loading one after the other without a bill, with no 5-minute pause, are logged as one order.
- **One door.** Bags leaving by a way this camera does not see are only found by a stock count.
- **Computer access.** Someone who can use this computer can close the app or delete its database. Keep it locked.
- **Vanished-item alerts are off by default.** Stacking hides bags during normal work, so each stored bag would raise a false alarm. Only turn it on for a camera that always sees every bag.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```
