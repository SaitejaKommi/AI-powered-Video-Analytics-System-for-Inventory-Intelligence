import cv2
import numpy as np


class MotionGate:
    """
    Tells whether anything is moving, so the model can rest while the shop is quiet.

    Costs about a millisecond a frame. It looks at a tiny grey copy of the
    picture, where the ticking clock printed on CCTV video is too small to matter.
    """

    SIZE = (160, 90)
    LEVEL = 18  # brightness change (0-255) that counts as a changed pixel

    def __init__(self, min_area=0.004, hold_frames=50):
        self.min_area = min_area
        self.hold_frames = hold_frames
        self._background = None
        self._hold = hold_frames  # look properly when the camera starts

    def active(self, frame):
        small = cv2.resize(frame, self.SIZE, interpolation=cv2.INTER_AREA)
        grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
        if self._background is None:
            self._background = grey.copy()
        changed = np.count_nonzero(cv2.absdiff(grey, self._background) > self.LEVEL) / grey.size
        cv2.accumulateWeighted(grey, self._background, 0.05)
        self._hold = self.hold_frames if changed >= self.min_area else self._hold - 1
        return self._hold > 0
