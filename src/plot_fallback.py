"""Minimal PNG line-plot writer using only the Python standard library.

Used by run_demo.py only when matplotlib cannot be imported. It draws
log-y line plots with axes, decade grid, tick labels, titles and a legend,
using a tiny built-in 3x5 bitmap font (text is shown in capitals).
"""
import math
import struct
import zlib

# 3x5 glyphs, rows top to bottom, 3 bits per row, '1' = ink.
_GLYPHS = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111",
    "3": "111001111001111", "4": "101101111001001", "5": "111100111001111",
    "6": "111100111101111", "7": "111001001001001", "8": "111101111101111",
    "9": "111101111001111", ".": "000000000000010", "-": "000000111000000",
    "(": "010100100100010", ")": "010001001001010", ",": "000000000010100",
    " ": "000000000000000", "=": "000111000111000",
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111",
}

BLACK = (0, 0, 0)
GRID = (220, 220, 220)
FRAME = (150, 150, 150)
WHITE = (255, 255, 255)


class Canvas:
    """RGB pixel buffer with a few drawing primitives."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.buf = bytearray(b"\xff" * (w * h * 3))

    def rect(self, x0, y0, x1, y1, c):
        """Filled rectangle, corners inclusive, clipped to the canvas."""
        x0, x1 = max(0, int(x0)), min(self.w - 1, int(x1))
        y0, y1 = max(0, int(y0)), min(self.h - 1, int(y1))
        if x1 < x0 or y1 < y0:
            return
        run = bytes(c) * (x1 - x0 + 1)
        for y in range(y0, y1 + 1):
            i = (y * self.w + x0) * 3
            self.buf[i:i + len(run)] = run

    def line(self, x0, y0, x1, y1, c, width=1, dash=None):
        """Straight line; dash is (on_px, off_px) or None for solid."""
        n = int(max(abs(x1 - x0), abs(y1 - y0))) or 1
        for k in range(n + 1):
            if dash and (k % (dash[0] + dash[1])) >= dash[0]:
                continue
            x = int(round(x0 + (x1 - x0) * k / n))
            y = int(round(y0 + (y1 - y0) * k / n))
            self.rect(x, y, x + width - 1, y + width - 1, c)

    def marker(self, x, y, kind, c, r=4):
        """'o' filled disk or 's' filled square centred at (x, y)."""
        if kind == "s":
            self.rect(x - r + 1, y - r + 1, x + r - 1, y + r - 1, c)
            return
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    self.rect(x + dx, y + dy, x + dx, y + dy, c)

    @staticmethod
    def text_width(s, scale=2):
        return max(0, len(s) * 4 * scale - scale)

    def text(self, x, y, s, c, scale=2):
        cx = int(x)
        for ch in s.upper():
            g = _GLYPHS.get(ch, _GLYPHS[" "])
            for r in range(5):
                for col in range(3):
                    if g[r * 3 + col] == "1":
                        self.rect(cx + col * scale, y + r * scale,
                                  cx + col * scale + scale - 1,
                                  y + r * scale + scale - 1, c)
            cx += 4 * scale

    def text_center(self, cx, y, s, c, scale=2):
        self.text(cx - self.text_width(s, scale) // 2, y, s, c, scale)

    def save(self, path):
        row = self.w * 3
        raw = b"".join(b"\x00" + bytes(self.buf[y * row:(y + 1) * row])
                        for y in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as fh:
            fh.write(png)


def _nice_ticks(lo, hi, max_ticks=6):
    span = hi - lo
    if span <= 0:
        return [lo]
    step = 100.0
    for cand in (0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 50.0, 100.0):
        if span / cand <= max_ticks - 1 + 1e-9:
            step = cand
            break
    k0 = math.ceil(lo / step - 1e-9)
    k1 = math.floor(hi / step + 1e-9)
    return [round(k * step, 10) for k in range(k0, k1 + 1)]


def _legend_score(box, polylines):
    """Count sampled curve points inside a candidate legend box."""
    x0, y0, x1, y1 = box
    hits = 0
    for pts in polylines:
        samples = list(pts)
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            for k in range(1, 20):
                samples.append((ax + (bx - ax) * k / 20.0, ay + (by - ay) * k / 20.0))
        for x, y in samples:
            if x0 - 4 <= x <= x1 + 4 and y0 - 4 <= y <= y1 + 4:
                hits += 1
    return hits


def _draw_panel(cv, p, left, top, right, bottom):
    series = p["series"]
    xs = [x for s in series for x in s["x"]]
    ys = [y for s in series for y in s["y"]]
    xmin, xmax = min(xs), max(xs)
    if xmax <= xmin:
        xmax = xmin + 1.0
    xpad = 0.04 * (xmax - xmin)
    x_lo, x_hi = xmin - xpad, xmax + xpad
    d_lo = math.floor(math.log10(min(ys)))
    d_hi = math.ceil(math.log10(max(ys)))
    if d_hi <= d_lo:
        d_hi = d_lo + 1
    h = bottom - top

    def X(x):
        return int(round(left + (x - x_lo) / (x_hi - x_lo) * (right - left)))

    def Y_log(lv):
        return int(round(bottom - (lv - d_lo) / float(d_hi - d_lo) * h))

    def Y(y):
        return Y_log(math.log10(y))

    cv.text_center((left + right) // 2, top - 34, p["title"], BLACK)
    cv.text(left, top - 16, p["ylabel"], BLACK)

    # Decade grid, labels and minor ticks.
    for d in range(d_lo, d_hi + 1):
        y = Y_log(d)
        cv.line(left, y, right, y, GRID)
        lab = "1E%d" % d
        cv.text(left - 6 - cv.text_width(lab), y - 5, lab, BLACK)
        cv.line(left - 5, y, left, y, BLACK)
        if d < d_hi:
            for m in range(2, 10):
                ym = Y_log(d + math.log10(m))
                cv.line(left - 3, ym, left, ym, BLACK)

    # X ticks.
    for v in _nice_ticks(xmin, xmax):
        x = X(v)
        cv.line(x, bottom, x, bottom + 4, BLACK)
        cv.text_center(x, bottom + 8, "%g" % v, BLACK)
    cv.text_center((left + right) // 2, bottom + 26, p["xlabel"], BLACK)

    # Frame.
    cv.line(left, top, right, top, BLACK)
    cv.line(left, bottom, right, bottom, BLACK)
    cv.line(left, top, left, bottom, BLACK)
    cv.line(right, top, right, bottom, BLACK)

    # Curves.
    polylines = []
    for s in series:
        pts = [(X(x), Y(y)) for x, y in zip(s["x"], s["y"])]
        polylines.append(pts)
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            cv.line(ax, ay, bx, by, s["color"], width=2, dash=s.get("dash"))
        if s.get("marker"):
            for x, y in pts:
                cv.marker(x, y, s["marker"], s["color"])

    # Legend in the emptiest corner.
    entries = [s for s in series if s.get("label")]
    if not entries:
        return
    lw = 36 + max(cv.text_width(s["label"]) for s in entries) + 8
    lh = 14 * len(entries) + 8
    corners = [(right - 8 - lw, top + 8), (left + 8, top + 8),
               (right - 8 - lw, bottom - 8 - lh), (left + 8, bottom - 8 - lh)]
    bx, by = min(corners, key=lambda c: _legend_score(
        (c[0], c[1], c[0] + lw, c[1] + lh), polylines))
    cv.rect(bx, by, bx + lw, by + lh, WHITE)
    cv.line(bx, by, bx + lw, by, FRAME)
    cv.line(bx, by + lh, bx + lw, by + lh, FRAME)
    cv.line(bx, by, bx, by + lh, FRAME)
    cv.line(bx + lw, by, bx + lw, by + lh, FRAME)
    for k, s in enumerate(entries):
        y = by + 6 + 14 * k
        cv.line(bx + 6, y + 4, bx + 30, y + 4, s["color"], width=2, dash=s.get("dash"))
        if s.get("marker"):
            cv.marker(bx + 18, y + 5, s["marker"], s["color"], r=3)
        cv.text(bx + 36, y, s["label"], BLACK)


def save_figure(path, panels, suptitle, width=900, height=480):
    """Draw side-by-side log-y panels and write a PNG.

    Each panel: dict(title, xlabel, ylabel, series=[dict(x, y, color,
    dash=None|(on, off), marker=None|'o'|'s', label=None|str)]).
    All y values must be positive.
    """
    cv = Canvas(width, height)
    cv.text_center(width // 2, 10, suptitle, BLACK)
    slot = width // len(panels)
    for i, p in enumerate(panels):
        _draw_panel(cv, p, i * slot + 70, 72, (i + 1) * slot - 20, height - 80)
    cv.save(path)
