"""A local 3D replay. The evaluator never runs in a drag or playback callback."""
from collections import OrderedDict
from time import perf_counter, sleep
import os
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw

from . import engine
from .scenarios import BANDWIDTH_PRESETS
from .replay_surface import Playback, ReplaySurface
from .engine_worker import TwinSession
from .widgets import (AMBER, BLUE, INK, MUTED, PALETTE, RED, TEAL, WHITE, Page,
                      action, field, font, label, line, panel, px)

DEFAULT = "原场景"
MODELS = {"AeroWorld": "model", "B6 物理": "B6", "B5 神经": "B5"}
SCENES = (*engine.SCENARIOS, *(f"P{i:02d}" for i in range(1, 13)))
BANDS = ("C2", "Coop", "Sens")
STYLES = ((BLUE, ()), (TEAL, (7, 4)), (AMBER, (7, 3, 2, 3)))


def curve_data(frames, chosen, models):
    """One source for the live plots and the paused, full-episode PNG."""
    if len(frames) != 50 or any(row["t"] != t for t, row in enumerate(frames, 1)):
        raise ValueError("需要按时隙排序的完整 50 槽记录。")
    truth = np.array([r["truth"][0] for r in frames])
    errors = [(name, np.abs(truth - [r[key][0] for r in frames]))
              for name, key in models.items() if key in frames[0]]
    eta = np.array([r["truth_eta"] for r in frames])
    estimate = np.array([r[models[chosen] + "_eta"] for r in frames])
    # Use actual event times. Not all scenarios compress bandwidth at 20
    # and a candidate may never qualify for a switch.
    changes = np.flatnonzero(np.diff(eta)) + 2
    revision = frames[-1]["revision"]
    events = {int(t): RED for t in changes}
    if revision and revision["effective"] <= 50:
        events[revision["effective"]] = TEAL
    return [("吞吐绝对误差 (Mb/s)", errors),
            ("带宽系数 η", [("真值", eta), (chosen, estimate)])], events


def timeline(twin, frames, target):
    """Return a fresh list. Seeking never modifies a previously delivered snapshot."""
    frames = list(frames)
    while len(frames) < target:
        frames.append(twin.step())
    return twin, frames


def delay(value):
    return "无交付" if value is None else f"{value:,.2f} ms"


class Sandbox(Page):
    def __init__(self, app):
        super().__init__(app)
        self.session = TwinSession()
        self.frames, self.config, self.i = [], None, 0
        self.cache = OrderedDict()
        self.playing, self.pending = False, None
        self.clock = self.menu = self.presenter = None
        self.completed = []
        self.visual_time = 1.
        self.changing = False
        self.heading, self.tilt, self.zoom = -.78, .68, 1.
        self.selected = 0
        self.drag = None
        top = self.controls()
        self.scenario = field(top, "场景", "C01", SCENES, 5)
        self.seed = field(top, "种子", 42, width=7)
        self.bw = field(top, "η", DEFAULT, [DEFAULT, *BANDWIDTH_PRESETS], 6)
        self.jam = field(top, "干扰", DEFAULT, [DEFAULT, "开启", "关闭"], 6)
        self.model = field(top, "预测", "AeroWorld", list(MODELS)[:3 if engine.has_b5() else 2], 10)
        self.model.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        self.seed.bind("<Return>", lambda _: self.reset())
        for widget in (self.scenario, self.bw, self.jam):
            widget.bind("<<ComboboxSelected>>", lambda _: self.reset())
        action(top, "重新推演", self.recompute, True)
        action(top, "重置视角", self.view_reset)
        track = self.controls()
        action(track, "保存快照", self.save, side="right")
        action(track, "后退", lambda: self.skip(-1))
        action(track, "播放", self.play, True)
        action(track, "暂停", self.pause)
        action(track, "前进", lambda: self.skip(1))
        self.speed = field(track, "", "1×", ["0.5×", "1×", "2×", "4×"], 5)
        self.speed.bind("<<ComboboxSelected>>", lambda _: self.play() if self.playing else None)
        for combo in (self.scenario, self.bw, self.jam, self.model, self.speed):
            combo.configure(postcommand=lambda widget=combo: self.hold_menu(widget))
        self.tick = label(track, "00 / 50", 14, BLUE, True, width=8)
        self.tick.pack(side="left")
        self.slider = ttk.Scale(track, from_=1, to=50, orient="horizontal", command=self.seek)
        self.slider.pack(side="left", fill="x", expand=True, padx=px(9))
        self.stats = label(self, "准备仿真环境、认证规则与离线权重…", 13, INK, True)
        self.stats.pack(anchor="w", pady=(0, px(8)))
        lower = panel(self, WHITE, 6)
        lower.pack(side="bottom", fill="x", pady=(px(8), 0))
        self.chart = tk.Canvas(lower, height=px(142), bg=WHITE, highlightthickness=0)
        self.chart.pack(fill="x")
        self.chart.bind("<Configure>", self.curves)
        self.chart.bind("<Button-1>", self.pick_time)
        body = panel(self, WHITE)
        body.pack(fill="both", expand=True)
        info = panel(body, WHITE, 10)
        info.pack(side="right", fill="y")
        self.badge = label(info, "慢路径  /  初始化", 12, TEAL, True, anchor="w")
        self.badge.pack(fill="x")
        self.timing = label(info, "", 12, MUTED, justify="left")
        self.timing.pack(anchor="w", pady=px(3))
        self.node = label(info, "", 14, INK, True)
        self.node.pack(anchor="w", pady=px(6))
        self.details = label(info, "", 12, INK, anchor="nw", justify="left", width=34)
        self.details.pack(fill="both", expand=True)
        self.readout = label(info, "", 12, BLUE, True, justify="left")
        self.readout.pack(anchor="w")
        west = panel(body, WHITE, 5)
        west.pack(fill="both", expand=True)
        bar = line(west)
        label(bar, "点选节点  ·  拖动旋转  ·  滚轮缩放", 12, MUTED).pack(side="left")
        for k, title in enumerate(BANDS):
            label(bar, "  ━ " + title, 11, PALETTE[k], True).pack(side="left")
        label(bar, "  ┄ 非视距", 11, MUTED).pack(side="left")
        bar = line(west)
        for title, color in (("● 在网", INK), ("● 选中", BLUE), ("● 退网", RED),
                             ("─ 历史航迹", MUTED)):
            label(bar, title, 12, color, True).pack(side="left", padx=(0, px(12)))
        self.jammer = label(bar, "", 12, MUTED, True)
        self.jammer.pack(side="right")
        self.map = tk.Canvas(west, width=1, height=1, bg="#F6FAFD", highlightthickness=0)
        self.map.pack(fill="both", expand=True)
        self.surface = ReplaySurface(self.map)
        self.map.bind("<Configure>", self.reproject)
        self.map.bind("<Unmap>", self.unmap)
        self.map.bind("<MouseWheel>", self.wheel)
        self.map.bind("<ButtonPress-1>", self.press)
        self.map.bind("<B1-Motion>", self.rotate)
        self.map.bind("<ButtonRelease-1>", self.pick)

    def options(self):
        seed = int(self.seed.get())
        if not 0 <= seed < 2**32:
            raise ValueError("种子需为 0 至 4294967295 的整数")
        bw = None if self.bw.get() == DEFAULT else float(self.bw.get())
        jam = {DEFAULT: None, "开启": True, "关闭": False}[self.jam.get()]
        return self.scenario.get(), seed, bw, jam

    def enter(self):
        if not self.frames and not self.working:
            self.reset()
        elif self.frames and not hasattr(self, "projected"):
            self.reproject()

    def leave(self):
        self.pause(retain=False)
        self.surface.clear()
        if hasattr(self, "projected"):
            del self.projected

    def close(self):
        try:
            self.leave()
        finally:
            self.app.close_session(self, self.session)
            self.cache.clear()

    def unmap(self, event):
        if self.playing and not self.app.closing:
            self.pause()

    def _stop_presenter(self):
        if self.presenter is not None:
            self.presenter.close(timeout=.12 if self.app.closing else 1.)
            self.presenter = None

    def _start_presenter(self):
        if os.name == "nt":
            from .presenter import Presenter
            # Tk retains its PhotoImage while the native child is visible.
            # Its two scratch buffers are only needed again on pause.
            self.surface.image = self.surface.underlay = self.surface.settled = None
            self.presenter = Presenter(self.map.winfo_id(), self.clock, self.frames, self.completed)

    def pause(self, *, retain=True):
        self._stop_presenter()
        if self.clock is not None:
            self.clock.close()
            self.clock = None
        self.menu = None
        playing, self.playing = self.playing, False
        if self.pending is not None:
            self.after_cancel(self.pending)
            self.pending = None
        if retain and playing and self.completed:
            t = self.completed[-1][1]
            self.render(int(t), t-int(t))

    def hold_menu(self, widget):
        """Called by ttk before posting, for both mouse and keyboard activation."""
        if self.playing:
            self.menu = widget
            self._stop_presenter()
            if self.completed:
                self.paints = len(self.completed)
                t = self.completed[-1][1]
                self.render(int(t), t-int(t))
            else:
                self.surface.retain()

    def play(self):
        self.pause()
        if not self.frames:
            self.reset()
            return
        if not hasattr(self, "projected"):
            return
        self.paints, self.completed = 0, []
        self.clock = Playback((self.surface.terrain, self.projected, self.selected),
                              self.visual_time if self.i < 50 else 1., float(self.speed.get()[:-1]))
        self.started = self.clock.started
        self.playing = True
        self._start_presenter()
        self.advance()

    def advance(self):
        self.pending = None
        if not self.playing:
            return
        try:
            if not self.map.winfo_viewable():
                self.pause()
                return
            if self.menu is not None:
                if self.menu.instate(("pressed",)):
                    self.pending = self.after(12, self.advance)
                    return
                self.menu = None
                self.clock.resume(self.visual_time)
                self._start_presenter()
            if self.presenter is not None:
                if self.presenter.error is not None:
                    raise self.presenter.error
                # The widget owner consumes actual completed frames, never
                # timer ticks. Keep the original slot sequence for readouts.
                end = len(self.completed)
                while self.paints < end:
                    t = self.completed[self.paints][1]
                    self.render(int(t), t - int(t), advancing=True)
                    self.paints += 1
                    if t >= 50.:
                        self.pause()
                        return
                self.pending = self.after(3, self.advance)
                return
            t = self.clock.visual()
            self.render(int(t), t - int(t), advancing=True)
            now = perf_counter()
            self.completed.append((now, t))
            self.paints += 1
            if t >= 50.:
                self.pause()
                return
            delay = self.clock.next_delay(now)
            self.pending = self.after(delay, self.advance) if delay else self.after_idle(self.advance)
        except Exception:
            self.pause()
            raise

    def recompute(self):
        self.cache.pop(self.options(), None)
        self.reset()

    def reset(self):
        self.pause()
        key = self.options()
        self.app.cancel(self, silent=True)
        if key in self.cache:
            self.use(key, self.cache[key], True)
            return
        self.stats.configure(text=f"{key[0]} · 正在计算 50 个时隙。新轨迹返回前保留上次画面。")
        self.run("批量推演", lambda: self.compute(key), lambda data: self.use(key, data, False))

    def compute(self, key):
        start = perf_counter()
        self.session.prepare()
        ready = perf_counter()
        twin = engine.Twin(*key, session=self.session)
        frames = twin.load()
        end = perf_counter()
        return frames, end - ready, end - start, twin.jam_windows

    def use(self, key, data, cached):
        self.pause()
        self.config = key
        self.cache[key] = data
        self.cache.move_to_end(key)
        if len(self.cache) > 3:
            self.cache.popitem(last=False)
        self.frames, elapsed, _, self.jam_windows = data
        prefix = "缓存 · 原" if cached else "本场 "
        self.timing.config(text=f"{prefix}50 槽推演 {elapsed*1000:.1f} ms\n"
                           f"引擎首次预热 {self.session.warmup:.2f} s")
        self.positions = np.stack([f["pos"] for f in self.frames])
        self.selected = 0
        self.i, self.visual_time = 1, 1.
        self.curves()
        self.reproject()

    def seek(self, value):
        if not self.changing and self.frames:
            self.pause()
            self.render(round(float(value)))

    def skip(self, delta):
        self.pause()
        if self.frames:
            self.render(min(50, max(1, self.i + delta)))

    def refresh(self):
        if self.frames:
            self.curves()
            self.render(self.i, self.visual_time-self.i)

    def curves(self, event=None):
        if not self.frames:
            return
        self.chart.delete("all")
        w, h = self.chart.winfo_width(), self.chart.winfo_height()
        panels, events = curve_data(self.frames, self.model.get(), MODELS)
        self.axes = []
        self.cursors = []
        self.cursor_px = []
        for j, (label_, series) in enumerate(panels):
            left, right = w*j/2 + px(50), w*(j+1)/2 - px(15)
            bottom, top = h - px(21), px(30)
            self.axes.append((left, right, top, bottom))
            self.chart.create_text(left-px(30), px(10), text=label_, anchor="w",
                                   fill=INK, font=font(12, True))
            limit = max(.01, *(float(values.max()) for _, values in series)) * 1.05
            for ratio in (0., .5, 1.):
                y = bottom - ratio*(bottom-top)
                self.chart.create_line(left, y, right, y, fill="#DFE9F2")
                self.chart.create_text(left-px(5), y, text=f"{limit*ratio:.3g}", anchor="e",
                                       font=font(10), fill=MUTED)
            xs = np.linspace(left, right, 50)
            for t, color in events.items():
                self.chart.create_line(xs[t-1], top, xs[t-1], bottom, fill=color, dash=(2, 4))
            ticks = set(events)
            for t in (1, 10, 20, 30, 40, 50):
                if all(abs(t - event_t) > 2 for event_t in events):
                    ticks.add(t)
            for t in sorted(ticks):
                self.chart.create_text(xs[t-1], bottom+px(12), text=str(t), font=font(11, t in events),
                                       fill=events.get(t, MUTED))
            x = right
            for idx in reversed(range(len(series))):
                name, values = series[idx]
                color, dash = STYLES[idx]
                tag = self.chart.create_text(x, px(10), text=name, anchor="e", fill=color,
                                             font=font(11, True))
                x = self.chart.bbox(tag)[0] - px(5)
                self.chart.create_line(x-px(22), px(10), x, px(10), fill=color, dash=dash,
                                       width=px(2))
                x -= px(34)
                ys = bottom - (bottom-top)*values / limit
                self.chart.create_line(*np.column_stack([xs, ys]).flatten(), fill=color,
                                       width=px(2), dash=dash)
        self.mark_time(self.visual_time)

    def mark_time(self, t):
        for i, (left, right, top, bottom) in enumerate(self.axes):
            x = left + (right-left)*(t-1)/49
            if i < len(self.cursors):
                if round(x) != self.cursor_px[i]:
                    self.chart.coords(self.cursors[i], x, top, x, bottom)
                    self.cursor_px[i] = round(x)
            else:
                self.cursor_px.append(round(x))
                self.cursors.append(self.chart.create_line(x, top, x, bottom, fill=RED, width=px(1)))

    def pick_time(self, event):
        if self.frames:
            for left, right, _, _ in self.axes:
                if left <= event.x <= right:
                    self.seek(1 + 49*(event.x-left) / (right-left))

    def view_reset(self):
        self.heading, self.tilt, self.zoom = -.78, .68, 1.
        self.selected, self.drag = 0, None
        self.reproject()
        if self.playing and self.frames:
            self.refresh()

    def save(self):
        if self.working or not self.frames or not hasattr(self, "projected"):
            self.app.info("请等待当前场景完成推演。", RED)
            return
        from .exports import export
        self.pause()
        export(self, f"Twin-{self.config[0]}-{self.i:02d}.png", self.snapshot)

    def snapshot(self, path):
        """Reproject a paused frame. No desktop pixels or other windows are captured."""
        from .exports import twin_png
        w, h = self.surface.terrain.size
        if self.surface.image is None:
            self.render(self.i, self.visual_time-self.i)
        # The export needs only the composed image. Rebuild the trail layer
        # on the next seek instead of holding it alongside the wide PNG.
        self.surface.underlay = self.surface.settled = None
        scene = self.surface.image
        row = self.frames[self.i-1]
        if w < 1680:
            view = ReplaySurface(None)
            nodes = self._project(view, 1680, round(h*1680/w))
            t, part = self.i, self.visual_time - self.i
            xy = nodes[t-1] * (1-part) + nodes[min(t, 49)] * part
            view.draw(view.terrain, row, xy, nodes, self.selected, t, part)
            view.underlay = view.terrain = None
            scene = view.image
        twin_png(path, scene, self.config, self.visual_time, row, self.selected, MODELS,
                 self.badge["text"], self.jammer["text"],
                 *curve_data(self.frames, self.model.get(), MODELS))

    def wheel(self, event):
        self.zoom = np.clip(self.zoom * (1.12 if event.delta > 0 else .89), .55, 4.)
        self.reproject()

    def press(self, event):
        self.drag = event.x, event.y, self.heading, self.tilt

    def rotate(self, event):
        if self.drag:
            x, y, yaw, tilt = self.drag
            self.heading = yaw + (event.x - x) / 190
            self.tilt = np.clip(tilt + (event.y - y) / 175, .2, 1.45)
            self.reproject()

    def pick(self, event):
        if self.drag and self.frames and hasattr(self, "projected"):
            x, y, *_ = self.drag
            if abs(x - event.x) + abs(y - event.y) < px(5):
                self.selected = int(np.linalg.norm(self.xy - [event.x, event.y], axis=1).argmin())
                self.render(self.i, self.visual_time-self.i)
        self.drag = None

    def reproject(self, event=None):
        """Orthographic 3-D camera. Rasterize the static terrain only on view changes."""
        if not self.frames or not self.winfo_manager():
            return
        w, h = self.map.winfo_width(), self.map.winfo_height()
        if min(w, h) < 5:
            return
        self.projected = nodes = self._project(self.surface, w, h)
        if self.clock is not None:
            # Publish one coherent, immutable camera state including hit targets.
            self.clock.snapshot = (self.surface.terrain, nodes, self.selected)
            t, part = self.i, self.visual_time - self.i
            self.xy = nodes[t-1] * (1-part) + nodes[min(t, 49)] * part
        if not self.playing or self.menu is not None:
            self.render(self.i, self.visual_time-self.i)

    def _project(self, target, w, h):
        x, y, z = self.frames[0]["terrain"]
        area = x.max()
        height = max(1., z.max(), self.positions[..., 2].max())
        c, s = np.cos(self.heading), np.sin(self.heading)
        u, v = np.cos(self.tilt), np.sin(self.tilt)
        scale = min(w*.66, h / (1.5*v+.38*u)) * self.zoom
        transform = np.array([[c, -s*v], [-s, -c*v], [0, -u*.3*area/height]]) * (scale/area)
        centre = np.array([w/2, h/2 + .15*u*scale])
        base = np.array([area/2, area/2, 0.])
        nodes = (self.positions - base) @ transform + centre
        nodes.setflags(write=False)
        surface = (np.stack([x, y, z], axis=-1) - base) @ transform + centre
        image = Image.new("RGB", (w, h), "#F6FAFD")
        paint = ImageDraw.Draw(image)
        depth = s*x[:-1:2, :-1:2] + c*y[:-1:2, :-1:2]
        order = np.argsort(depth.ravel(), kind="stable")[::-1]
        grid = surface[::2, ::2]
        tiles = np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], axis=2)
        heights = np.minimum(1., z[1::2, 1::2].reshape(-1, 1) / height)
        colors = ([204, 235, 230] - heights * [68, 78, 122]).astype(int)
        corners = tiles.reshape(-1, 8)[order].tolist()
        for points, fill, edge in zip(corners, colors[order].tolist(), (colors[order]-10).tolist(),
                                      strict=True):
            paint.polygon(points, fill=tuple(fill), outline=tuple(edge))
        axes = []
        for point, title in [([0, 0, 0], "O"), ([area, 0, 0], "X"), ([0, area, 0], "Y"),
                             ([0, 0, height], "Z")]:
            axes.append(((np.array(point)-base) @ transform + centre, title))
        target.configure(image, axes, area, .3*area/height)
        return nodes

    def render(self, t, fraction=0., *, advancing=False):
        row = self.frames[t-1]
        settled = self.i == t and advancing and self.paints > 0
        self.i, self.visual_time = t, t + fraction
        # Redraw the scale and graph cursors only when they move by a pixel.
        # The projection still advances at full precision on every frame.
        scale = self.slider.winfo_width() / 49
        if not settled or round(self.slider.get()*scale) != round(self.visual_time*scale):
            self.changing = True
            try:
                self.slider.set(self.visual_time)
            finally:
                self.changing = False
        self.mark_time(self.visual_time)
        if not hasattr(self, "projected"):
            return
        # Only the camera view and time cursors interpolate. The links, node
        # status and every numerical readout come from the last settled slot.
        snapshot = self.surface.terrain, self.projected, self.selected
        if self.clock is not None and not advancing:
            self.clock.snapshot = snapshot
        terrain, projected, i = self.clock.snapshot if advancing else snapshot
        self.xy = projected[t-1] * (1-fraction) + projected[min(t, 49)] * fraction
        if self.presenter is None:
            if self.surface.image is None:
                self.surface.image = Image.new("RGB", terrain.size)
            self.surface.draw(terrain, row, self.xy, projected, i, t, fraction)
            if advancing:
                self.surface.present()
            else:
                self.surface.retain()
        if settled:
            return
        self.tick.config(text=f"{t:02d} / 50")
        intervals = "、".join(f"{a}–{b}" for a, b in self.jam_windows)
        active = any(a <= t <= b for a, b in self.jam_windows)
        status = "干扰激活" if active else "干扰时段"
        self.jammer.config(text=f"{status}  t={intervals}" if intervals else "无外部干扰",
                           fg=RED if active else MUTED)
        k = MODELS[self.model.get()]
        los = sum(link[-1] for link in row["links"])
        self.stats.config(text=(f"{self.config[0]}   已交付流平均排队与传播时延 {delay(row['delay_ms'])}    "
                                f"零服务 {row['blocked']} / {row['flows']}    η {row['truth_eta']:.2f}    "
                                f"在网 {row['alive'].sum()} / {len(self.xy)}    视距 / 非视距 {los} / {len(row['links']) - los}"))
        change = row["revision"]
        badge = "慢路径  ·  监测中"
        if change:
            badge = f"t={change['detected']} 检出 → t={change['effective']} "
            badge += "切换生效" if t >= change["effective"] else "待切换"
        if row["holds"]:
            badge += f" · 参考悬停 {row['holds']} 次"
        self.badge.config(text=badge)
        self.node.config(text=f"UAV {i:02d}  /  {'在网' if row['alive'][i] else '离线'}")
        xyz = "  ".join(f"{q:.1f}" for q in row["pos"][i])
        vel = "  ".join(f"{q:.2f}" for q in row["vel"][i])
        caps = " / ".join(f"{q:.2f}" for q in row["peaks"][i])
        self.details.config(text=f"坐标 (m)\n{xyz}\n速度 (m/s)\n{vel}\n剩余能量 {row['energy'][i]:,.0f} J\n"
                            f"净空裕度 {row['clearance'][i]:,.1f} m\n出向峰值 C2 / Coop / Sens (Mb/s)\n{caps}")
        self.readout.config(text=f"真值 / {self.model.get()}\n吞吐 {row['truth'][0]:.1f} / {row[k][0]:.1f} Mb/s\n"
                            f"积压 {row['truth'][1]:.1f} / {row[k][1]:.1f} Mbit\n"
                            f"预测交付时延 {delay(row[k+'_delay_ms'])}")

    def test(self):
        self.seek(23)
        self.skip(1)
        if (self.i != 24 or len(self.frames) != 50 or not self.map.find_withtag("moving")
                or self.frames[0]["terrain"] is not self.frames[-1]["terrain"]):
            raise RuntimeError("Missing batch replay or terrain")
        cold = self.cache[self.config][2]
        original = self.config
        self.seed.delete(0, "end")
        self.seed.insert(0, "43")
        self.reset()
        self.app.settle()
        warm = self.cache[self.config][2]
        self.seed.delete(0, "end")
        self.seed.insert(0, "42")
        self.reset()
        if self.config != original:
            raise RuntimeError("Wrong data after changing seed")
        self.play()
        try:
            while perf_counter()-self.started < 2.:
                self.app.root.update()
                sleep(.001)
            elapsed = perf_counter()-self.started
        finally:
            self.pause()
        start = perf_counter()
        for t in (1, 50, 23, 12, 24):
            self.seek(t)
            self.app.root.update_idletasks()
        self.app.root.update()
        print(f"Twin 50 slots, C01/42 cold={cold:.4f}s, C01/43 warm={warm:.4f}s, "
              f"client renders={(self.paints-1)/elapsed:.2f}/s, "
              f"5 seeks mean={(perf_counter()-start)*200:.2f}ms", flush=True)
        if self.paints < 2 or self.i != 24:
            raise RuntimeError("Playback failed")
