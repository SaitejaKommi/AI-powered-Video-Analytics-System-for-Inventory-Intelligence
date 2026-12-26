import math

_DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


class LineCrossingCounter:
    """
    Reports when a tracked object's centre moves from one side of a line to the other.

    An object only switches sides once its centre is clear of the line by a
    quarter of its box size, so a bag held still on the line does not flicker
    between IN and OUT.
    """

    def __init__(self, line, in_direction, forget_after=300, margin=0.25):
        self.line = line
        self.in_direction = in_direction
        self.forget_after = forget_after
        self.margin = margin
        self._tracks = {}  # id -> [side, (x, y), last seen frame]
        self._frame = 0

    def update(self, tracks, frame_size):
        """Returns [(track_id, "IN" | "OUT"), ...] for this frame."""
        self._frame += 1
        w, h = frame_size
        ax, ay, bx, by = (v * s for v, s in zip(self.line, (w, h, w, h)))
        length = math.hypot(bx - ax, by - ay)
        nx, ny = (by - ay) / length, -(bx - ax) / length
        dx, dy = _DIRECTIONS[self.in_direction]
        if nx * dx + ny * dy < 0:  # make the normal point into storage
            nx, ny = -nx, -ny

        crossings = []
        for t in tracks:
            x1, y1, x2, y2 = t["bbox"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            distance = (cx - ax) * nx + (cy - ay) * ny
            # Half the box's extent along the normal, scaled so 0.25 = quarter box.
            clearance = self.margin * (abs(nx) * (x2 - x1) + abs(ny) * (y2 - y1))
            known = self._tracks.get(t["id"])
            if abs(distance) < clearance:
                if known:
                    known[2] = self._frame
                continue

            side = 1 if distance > 0 else -1
            if known and known[0] != side and self._within_segment(known[1], (cx, cy), (ax, ay, bx, by)):
                crossings.append((t["id"], "IN" if side == 1 else "OUT"))
            self._tracks[t["id"]] = [side, (cx, cy), self._frame]

        self._tracks = {
            i: s for i, s in self._tracks.items() if self._frame - s[2] <= self.forget_after}
        return crossings

    @staticmethod
    def _within_segment(p, q, line):
        """Does the path p -> q pass between the line's two ends, not around them?"""
        ax, ay, bx, by = line
        path_x, path_y = q[0] - p[0], q[1] - p[1]
        line_x, line_y = bx - ax, by - ay
        denominator = path_x * line_y - path_y * line_x
        if denominator == 0:
            return False
        along = ((ax - p[0]) * path_y - (ay - p[1]) * path_x) / denominator
        return 0 <= along <= 1
