"""Buffered drawing for the interactive 3D replay. No engine calls on this path."""
import os
from threading import get_ident
from time import perf_counter, sleep
from functools import lru_cache
from math import hypot

from PIL import Image, ImageDraw, ImageFont, ImageTk

from .widgets import BLUE, INK, MUTED, PALETTE, RED, WHITE, px

if os.name == "nt":
    import ctypes
    from PIL import ImageWin


class Playback:
    """One timeline. Only the owner of a display surface can paint it."""
    def __init__(self, snapshot, origin, speed):
        self.snapshot = snapshot
        self.origin, self.speed = origin, speed
        self.period = 1 / (120 if os.name == "nt" else 60)
        self.previous_priority = None
        if os.name == "nt":
            api = ctypes.windll.kernel32
            api.GetCurrentThread.restype = ctypes.c_void_p
            self.thread = ctypes.c_void_p(api.GetCurrentThread())
            prior = api.GetThreadPriority(self.thread)
            if prior == 0 and api.SetThreadPriority(self.thread, 1):  # ABOVE_NORMAL
                self.previous_priority = prior
        self.started = self.target = perf_counter()
        self.yield_at = self.started + .1

    def visual(self):
        return min(50., self.origin + (perf_counter() - self.started) * self.speed)

    def resume(self, visual):
        self.origin = visual
        self.started = self.target = perf_counter()

    def next_delay(self, now):
        # Keep at most one callback. Native Tcl timers can be coalesced by
        # Windows, so use an idle callback after input/layout events, with a
        # short high-resolution wait. Periodically drain nested update loops.
        self.target = max(self.target + self.period, now)
        if os.name != "nt":
            return max(1, round((self.target - now) * 1000))
        if now >= self.yield_at:
            self.yield_at = now + .1
            return 1
        if now < self.target:
            sleep(min(.004, self.target-now))
        return 0

    def close(self):
        if self.previous_priority is not None:
            ctypes.windll.kernel32.SetThreadPriority(self.thread, self.previous_priority)
            self.previous_priority = None


@lru_cache(maxsize=12)
def face(size, bold=False):
    try:
        return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size)
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=256)
def marker(r, colour, dx, dy):
    """Small antialiased sprites at eighth-pixel offsets for slow-moving UAVs."""
    side = 2*r + 5
    sprite = Image.new("RGBA", (side*8, side*8))
    pencil = ImageDraw.Draw(sprite)
    pencil.ellipse((16+dx, 16+dy, 16+dx+16*r, 16+dy+16*r),
                   fill=colour, outline=WHITE, width=8)
    return sprite.resize((side, side), Image.Resampling.LANCZOS)


def dashed(pen, a, b, colour, width):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = hypot(dx, dy)
    if length:
        dx, dy = dx/length, dy/length
        for start in range(0, int(length)+1, 8):
            end = min(length, start+4)
            pen.line((a[0]+dx*start, a[1]+dy*start, a[0]+dx*end, a[1]+dy*end),
                     fill=colour, width=width)


class ReplaySurface:
    """A complete, reusable RGB frame plus its Windows device-independent bitmap.

    Tk owns the canvas, input bindings and static image. Playback uses the same
    renderer but blits the composed bitmap once instead of invalidating the
    canvas separately for hundreds of links and points. The final frame is
    retained by Tk on pause, expose and window restoration.
    """
    def __init__(self, canvas):
        self.canvas = canvas
        self.owner = get_ident()
        self.item = self.photo = self.dib = self.image = None
        if os.name == "nt":
            self.api = ctypes.WinDLL("user32")
            self.api.GetDC.restype = ctypes.c_void_p

    def clear(self):
        """Keep no full-resolution bitmaps for a hidden page."""
        if self.item is not None:
            self.canvas.delete(self.item)
        self.item = self.photo = self.dib = self.image = None
        self.terrain = self.underlay = self.settled = None

    def configure(self, terrain, axes, area, magnification):
        pen = ImageDraw.Draw(terrain)
        for xy, title in axes:
            pen.text(tuple(xy), title, font=face(px(11), True), anchor="mm", fill=MUTED)
        pen.text((px(7), terrain.height-px(8)),
                 f"水平边长 {area/1000:.1f} km  ·  高度放大 {magnification:.1f}×",
                 anchor="ls", fill=MUTED, font=face(px(10)))
        # This image is newly rasterized on every projection. No reference
        # published to a clock is ever reused as a writable destination.
        terrain.readonly = 1
        self.terrain = terrain
        self.settled = None
        if self.image is None or self.image.size != terrain.size:
            self.image = Image.new("RGB", terrain.size)

    def draw(self, terrain, row, xy, projected, selected, t, fraction):
        if self.settled != t:
            if getattr(self, "underlay", None) is None or self.underlay.size != terrain.size:
                self.underlay = terrain.copy()
            else:
                self.underlay.paste(terrain)
            if t > 1:
                pen = ImageDraw.Draw(self.underlay)
                for path in projected[max(0, t-10):t].transpose(1, 0, 2):
                    pen.line(path.ravel().tolist(), fill="#91AABB")
            self.settled = t
        image = self.image
        image.paste(self.underlay)
        pen = ImageDraw.Draw(image)
        points = xy.tolist()
        width = px(1)
        for a, b, band, visible in row["links"]:
            if visible:
                pen.line((*points[a], *points[b]), fill=PALETTE[band], width=width)
            else:
                dashed(pen, points[a], points[b], PALETTE[band], width)
        for j, ((x, y), live) in enumerate(zip(points, row["alive"], strict=True)):
            r = px(5 if j == selected else 3)
            colour = (BLUE if j == selected else INK) if live else RED
            ix, dx = divmod(round(x*8), 8)
            iy, dy = divmod(round(y*8), 8)
            glyph = marker(r, colour, dx, dy)
            image.paste(glyph, (ix-r-2, iy-r-2), glyph)
        x, y = points[selected]
        pen.text((x+px(9), y-px(12)), f"UAV {selected:02d}", anchor="lm",
                 fill=BLUE, font=face(px(12), True))
        pen.text((image.width-px(7), image.height-px(8)), f"画面插值  {t+fraction:06.3f} / 50",
                 anchor="rs", fill=MUTED, font=face(px(10)))

    def present(self, window=None):
        """Publish exactly once, after composition, on the window owner."""
        if get_ident() != self.owner:
            raise RuntimeError("Only the owner thread can present a replay frame")
        if self.canvas is not None:
            if window is not None:
                raise RuntimeError("Tk canvas cannot target a native child")
            self.retain()
            self.canvas.update_idletasks()
            return
        self.dib.paste(self.image)
        if not window:
            raise RuntimeError("Missing native surface")
        hwnd = ctypes.c_void_p(window)
        dc = ctypes.c_void_p(self.api.GetDC(hwnd))
        if not dc:
            raise OSError("播放窗口已失效")
        try:
            self.dib.expose(ImageWin.HDC(dc.value))
            if not ctypes.windll.gdi32.GdiFlush():
                raise OSError("无法完成窗口位图绘制")
        finally:
            self.api.ReleaseDC(hwnd, dc)

    def retain(self):
        """Keep the current complete image for Tk's ordinary paint cycle."""
        if self.image is None:
            return
        if self.photo and self.image.size == (self.photo.width(), self.photo.height()):
            self.photo.paste(self.image)
        else:
            self.photo = ImageTk.PhotoImage(self.image, master=self.canvas)
            if self.item is None:
                self.item = self.canvas.create_image(0, 0, image=self.photo, anchor="nw", tags="moving")
            else:
                self.canvas.itemconfigure(self.item, image=self.photo)
