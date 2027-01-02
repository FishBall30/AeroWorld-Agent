"""Full-resolution Tk vector plots and independent high-DPI Matplotlib output."""
import math
import tkinter as tk
from tkinter import font as tkfont

from . import widgets
from .widgets import BG, BLUE, EDGE, INK, MUTED, RED, TEAL, WHITE, px


PROBE = (("主动 JSD", BLUE), ("被动观测", TEAL))
ENTROPY = "五假设后验熵 (bit)   /   被动观测不实施干预"
HORIZON = "有效视野 (槽)   /   未选择时记 0"
WARM = "预热期 (<6样本)"
SUPPORT = "全支持集 [0, 20]"
BAND = "#B2DDFC"
HYPOTHESES = tuple(f"B0{i}" for i in range(1, 6))


def _runs(rows, *keys):
    """Keep gaps in both confidence sets and lines. Do not interpolate across missing slots."""
    run = []
    for row in rows:
        if all(math.isfinite(row[k]) for k in keys):
            run.append(row)
        elif run:
            yield run
            run = []
    if run:
        yield run


class DiagnosisControls:
    """Keyboard and pointer actions on the same surface as the chart.

    Text editing and value lists use native Tk widgets on demand. The toolbar
    and plots are painted by the same canvas redisplay on each tab switch.
    """
    labels = ("种子", "B组场景", "C组场景", "水平 α")
    actions = ("探测与校准", "逐步探测", "保存 PNG", "导出 CSV")
    widths = (75, 58, 58, 61, 100, 86, 73, 68, 68)

    def __init__(self, plot, page, save):
        self.c = c = plot.canvas
        self.app = page.app
        self.font = plot.fonts["tick"]
        self.bold = plot.fonts["button"]
        self.values = (page.seed, page.case_b, page.case_c, page.alpha, page.live)
        self.commands = (page.run_all, page.replay, save, page.save_csv)
        self.lists = {1: [f"B0{i+1}" for i in range(5)], 2: [f"C0{i+1}" for i in range(5)],
                      3: ["0.05", "0.10", "0.15", "0.20"]}
        self.active = self.hover = self.editor = None
        self.positions = []
        self.menus = {}
        c.configure(takefocus=True)
        c.bind("<Button-1>", self.click)
        c.bind("<Motion>", self.motion)
        c.bind("<Leave>", lambda _: self.point(None))
        c.bind("<FocusIn>", lambda _: self.select(self.active if self.active is not None else 0))
        c.bind("<FocusOut>", lambda _: self.ring(None))
        for key, step in (("Tab", 1), ("Shift-Tab", -1), ("Right", 1), ("Left", -1)):
            c.bind(f"<{key}>", lambda _, n=step: self.move(n))
        for key in ("Return", "space"):
            c.bind(f"<{key}>", lambda _: self.activate())
        for key in ("F4", "Alt-Down", "Down", "Up"):
            c.bind(f"<{key}>", lambda _: self.activate() if self.active in self.lists else None)
        c.bind("<KeyPress>", self.type_digit)

    def _style(self, i):
        if self.hover == i:
            return ("#1155A9" if i == 5 else "#CFE6FC" if i > 5 else "#EFF7FF"), BLUE
        color = WHITE if i < 5 else BLUE if i == 5 else "#E6F0FB"
        return color, EDGE if i < 4 else color

    def draw(self):
        c = self.c
        c.delete("controls")
        # 887 logical pixels including labels at the smallest supported width.
        # Spend extra space on hit targets and grouping, not wider text glyphs.
        extra = max(0, min(12, (c.winfo_width() / widgets.SCALE - 895) // 17))
        x = 10
        self.positions.clear()
        for i, span in enumerate(self.widths):
            if i < len(self.labels):
                c.create_text(px(x), px(23), anchor="w", text=self.labels[i], font=self.font,
                              fill=MUTED, tags=("controls", "field_label"))
                x += (29, 49, 49, 44)[i]
            width = span + extra
            self.positions.append((x, width))
            a, b, m = px(x), px(x+width), px(23)
            x += width + 7 + extra
            tags = ("controls", f"control{i}")
            color, edge = self._style(i)
            c.create_rectangle(a, px(8), b, px(38), outline=edge, fill=color,
                               tags=(*tags, f"border{i}"))
            if i < 4:
                value = str(self.values[i].get())
                if i:
                    c.create_polygon(b-px(15), m-px(2), b-px(6), m-px(2), b-px(10), m+px(3),
                                     fill=MUTED, tags=tags)
                font = self.font if len(value) <= 6 else widgets.font(8)
                c.create_text(a+px(7), m, text=value, font=font, fill=INK, anchor="w", tags=tags)
            elif i == 4:
                yes = self.values[i].get()
                c.create_rectangle(a+px(3), m-px(6), a+px(15), m+px(6), fill=BLUE if yes else WHITE,
                                   outline=BLUE if yes else MUTED, tags=tags)
                if yes:
                    c.create_line(a+px(5), m, a+px(8), m+px(3), a+px(13), m-px(3),
                                  width=px(1.5), fill=WHITE, tags=tags)
                c.create_text(a+px(20), m, text="强制实时校准", fill=INK, font=self.font, anchor="w", tags=tags)
            else:
                text = self.actions[i-5]
                c.create_text((a+b)/2, m, text=text, fill=WHITE if i == 5 else BLUE, font=self.bold, tags=tags)
        if self.editor is not None:
            self.editor.place_configure(width=px(self.positions[0][1]))
        self.ring(self.active if self.c.tk.call("focus") == str(self.c) else None)

    def ring(self, i):
        self.c.delete("focus")
        if i is not None:
            x, w = self.positions[i]
            self.c.create_rectangle(px(x-2), px(6), px(x+w+2), px(40), width=px(1), outline=BLUE, tags="focus")

    def select(self, i):
        self.active = i
        self.ring(i)

    def move(self, step):
        i = (self.active or 0) + step
        if 0 <= i < len(self.positions):
            self.select(i)
            return "break"
        self.active = None

    def locate(self, event):
        if px(8) <= event.y <= px(38):
            return next((i for i, (x, w) in enumerate(self.positions) if px(x) <= event.x <= px(x+w)), None)

    def point(self, i):
        if i != self.hover:
            previous = self.hover
            self.hover = i
            for index in (previous, i):
                if index is not None:
                    fill, edge = self._style(index)
                    self.c.itemconfigure(f"border{index}", fill=fill, outline=edge)
            self.c.configure(cursor="" if i is None else "xterm" if i == 0 else "hand2")

    def motion(self, event):
        self.point(self.locate(event))

    def click(self, event):
        i = self.locate(event)
        if not self.end_edit():
            return
        if i is not None:
            self.c.focus_set()
            self.select(i)
            self.activate()

    def activate(self):
        i = self.active
        if i == 0:
            self.edit()
        elif i in self.lists:
            self.popup(i)
        elif i == 4:
            self.values[4].set(not self.values[4].get())
            self.draw()
        elif i is not None:
            self.commands[i-5]()
        return "break"

    def popup(self, i):
        if i not in self.menus:
            menu = self.menus[i] = tk.Menu(self.c, tearoff=False)
            for value in self.lists[i]:
                menu.add_radiobutton(label=value, value=value, variable=self.values[i],
                                     command=self.chosen, font=self.font)
        menu = self.menus[i]
        try:
            menu.tk_popup(self.c.winfo_rootx()+px(self.positions[i][0]), self.c.winfo_rooty()+px(39))
        finally:
            menu.grab_release()

    def chosen(self):
        self.draw()
        self.commands[0]()

    def type_digit(self, event):
        if self.active == 0 and event.char.isdecimal():
            self.edit(event.char)
            return "break"

    def edit(self, first=None):
        from tkinter import ttk
        if not self.end_edit():
            return
        entry = self.editor = ttk.Entry(self.c, font=self.font)
        x, w = self.positions[0]
        entry.place(x=px(x), y=px(7), width=px(w), height=px(32))
        entry.insert(0, first if first is not None else self.values[0].get())
        if first is None:
            entry.selection_range(0, "end")
        entry.focus_set()
        entry.bind("<FocusOut>", lambda _: self.end_edit())
        entry.bind("<Escape>", lambda _: self.finish(cancel=True))
        entry.bind("<Return>", lambda _: self.finish(apply=True))
        entry.bind("<Tab>", lambda _: self.finish(next_field=True))
        entry.bind("<Shift-Tab>", lambda _: self.finish())

    def finish(self, *, cancel=False, apply=False, next_field=False):
        if self.end_edit(cancel=cancel):
            self.c.focus_set()
            self.select(1 if next_field else 0)
            if apply:
                self.commands[0]()
        return "break"

    def end_edit(self, *, cancel=False):
        if self.editor is None:
            return True
        entry = self.editor
        value = entry.get().strip()
        if not cancel:
            if not value.isdecimal() or len(value) > 10 or int(value) >= 2**32:
                self.app.info("种子需为 0 至 4294967295 的整数。请更正或按 Esc 取消。", RED)
                entry.selection_range(0, "end")
                return False
            self.values[0].set(str(int(value)))
        self.editor = None
        entry.destroy()
        self.draw()
        return True


class DiagnosisPlot:
    def __init__(self, parent):
        self.canvas = tk.Canvas(parent, width=1, height=1, background=WHITE, borderwidth=0,
                                highlightthickness=0)
        self.canvas.pack_propagate(False)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<Expose>", self.resize)
        self.size = None
        self.series = self.rows = None
        # Named fonts avoid resolving a Windows font for every tick label.
        self.fonts = {key: tkfont.Font(root=parent, family=widgets.FAMILY, size=-px(size), weight=weight)
                      for key, size, weight in (("tick", 12, "normal"), ("title", 14, "bold"),
                                                ("status", 13, "bold"), ("button", 12, "bold"))}
        self.messages = {"probe_status": "启动五假设后验推断与到期区间复核…"}

    def message(self, key, text):
        self.messages[key] = text
        self.canvas.itemconfigure(key, text=text)

    def _header(self, width):
        c = self.canvas
        c.delete("header")
        c.create_rectangle(0, px(46), width, px(55), fill=BG, outline="", tags="header")
        c.create_text(px(10), px(71), anchor="w", font=self.fonts["status"], fill=INK, tags="header",
                      text="B01 地形遮挡   ·   B02 宽带干扰   ·   B03 切片争用   ·   B04 延迟停滞   ·   B05 中继级联")
        for tag, y, color in (("progress", 71, BLUE), ("probe_status", 92, BLUE), ("summary", 113, TEAL)):
            c.create_text(width-px(12) if tag == "progress" else px(10), px(y), tags=("header", tag),
                          anchor="e" if tag == "progress" else "w", text=self.messages.get(tag, ""),
                          font=self.fonts["status"], fill=color)

    def resize(self, event):
        # The first Configure precedes Map on Windows. Painting the full panel
        # then would duplicate the first Expose. Expose can be a partial region.
        if not self.canvas.winfo_ismapped():
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(width, height) > 1 and self.size != (width, height):
            self.size = width, height
            self._header(width)
            self.controls.draw()
            self._probe()
            self._evolution()

    def update_probe(self, scenario, steps, series):
        self.posterior = f"{scenario}   /   后验概率 · 最高 {max(series[0][0]):.2%}"
        self.steps, self.series = steps, series
        self._probe()

    def update_evolution(self, scenario, rows, onset, switch):
        self.peak = f"{scenario}   /   节点平均 C2 峰值 (Mb/s)"
        self.rows, self.onset, self.switch = rows, onset, switch
        self._evolution()

    def _text(self, x, y, value, anchor="center", *, title=False):
        self.canvas.create_text(x, y, text=value, anchor=anchor, fill=INK if title else MUTED,
                                font=self.fonts["title" if title else "tick"], tags=self.tag)

    def _line(self, points, color=EDGE, width=1, dash=None, role=""):
        self.canvas.create_line(*points, fill=color, width=width, dash=dash, capstyle="round",
                                joinstyle="round", tags=(self.tag, role) if role else self.tag)

    def _axes(self, index, title, xlim, ylim, xticks, yticks, legend, xlabel=""):
        width, height = self.size
        height -= px(129)
        cell = width / 2
        left = cell * (index % 2) + px(43)
        right = left + cell - px(69)
        origin = px(129) + height / 2 * (index // 2)
        top = origin + px(57)
        bottom = max(top+1, origin + height / 2 - px(38))
        x = lambda k: left + (right-left) * (k-xlim[0]) / (xlim[1]-xlim[0])
        y = lambda v: bottom - (bottom-top) * (v-ylim[0]) / (ylim[1]-ylim[0])
        self._text(left, origin+px(12), title, "w", title=True)
        self._text(right, origin+px(12), xlabel, "e")
        cursor = left
        mid = origin + px(35)
        compact = index == 2 and right-left < px(510)
        sample = px(16 if compact else 23)
        for label, color, symbol in legend:
            if symbol == "area":
                self.canvas.create_rectangle(cursor, mid-px(5), cursor+sample, mid+px(5),
                                             fill=color, outline="", tags=self.tag)
            else:
                self._line([(cursor, mid), (cursor+sample, mid)], color, px(2), symbol)
            self._text(cursor+sample+px(5), mid, label, "w")
            cursor += px((30 if compact else 48) + 12*len(label))
        if index == 2:
            self._text(right, mid, ("<6样本" if compact else WARM) + " · " + SUPPORT, "e")
        for v in yticks:
            self._line([(left, y(v)), (right, y(v))])
            self._text(left-px(7), y(v), f"{v:g}", "e")
        for k in xticks:
            if index:
                self._line([(x(k), top), (x(k), bottom)])
            self._text(x(k), bottom+px(14), HYPOTHESES[k] if not index else str(k))
        self._line([(left, top), (left, bottom), (right, bottom)])
        return x, y

    def _probe(self):
        if not self.size or not self.series:
            return
        self.tag = "probe"
        c = self.canvas
        c.delete(self.tag)
        x, y = self._axes(0, self.posterior, (-.55, 4.55), (0, 1.04), range(5),
                          (0, .2, .4, .6, .8, 1), [(s, col, "area") for s, col in PROBE])
        t, h = self._axes(1, ENTROPY, (-.05, self.steps+.05), (-.1, 2.5), range(self.steps+1),
                          (0, .5, 1, 1.5, 2, 2.5), [(s, col, None) for s, col in PROBE], "干预次数")
        for arm, (values, sequence) in enumerate(self.series):
            color = PROBE[arm][1]
            for i, value in enumerate(values):
                start = i + .36 * (arm-1)
                c.create_rectangle(x(start), y(0), x(start+.36), y(value), fill=color, outline="",
                                   tags=(self.tag, "bar"))
            points = [(t(k), h(value)) for k, value in enumerate(sequence)]
            if len(points) > 1:
                self._line(points, color, px(2), role="entropy")
            r = px(3)
            for a, b in points:
                c.create_oval(a-r, b-r, a+r, b+r, fill=color, outline=WHITE, tags=self.tag)

    def _evolution(self):
        if not self.size or not self.rows:
            return
        self.tag = "evolution"
        c = self.canvas
        c.delete(self.tag)
        dashed = (px(6), px(4))
        dotted = (px(1), px(3))
        ticks = (1, 10, 20, 30, 40, 50)
        events = [("突变", RED, dotted, self.onset)]
        if self.switch != "—":
            events.append(("规则切换", BLUE, dashed, self.switch))
        x, y = self._axes(2, self.peak, (1, 50), (0, 21), ticks, (0, 5, 10, 15, 20),
                          [("区间端点均值", BAND, "area"), ("回执", INK, None),
                           ("一步预测", BLUE, dashed)], "时隙")
        t, h = self._axes(3, HORIZON, (1, 50), (-.4, 10.8), ticks, range(0, 11, 2),
                          [("视野中位数", TEAL, None)] + [r[:3] for r in events], "时隙")
        c.create_rectangle(x(1), y(20), x(7.5), y(0), fill="#EAF0F5", outline="#A7B8CB",
                           dash=dashed, tags=(self.tag, "warm"))
        for rows in _runs(self.rows[7:], "lo", "hi"):
            band = [(x(r["t"]), y(r["hi"])) for r in rows]
            band += [(x(r["t"]), y(r["lo"])) for r in reversed(rows)]
            if len(band) >= 4:
                c.create_polygon(*band, fill=BAND, outline="", tags=(self.tag, "band"))
        for key, color, dash in (("actual", INK, None), ("point", BLUE, dashed)):
            for rows in _runs(self.rows, key):
                if len(rows) > 1:
                    self._line([(x(r["t"]), y(r[key])) for r in rows], color, px(2), dash, key)
        for rows in _runs(self.rows, "safe"):
            steps = []
            for row in rows:
                a, b = t(row["t"]), h(row["safe"])
                if steps:
                    steps.append((a, steps[-1][1]))
                steps.append((a, b))
            # Like Matplotlib's where="post", a valid horizon persists until
            # the next boundary, even if there is no new issuance at slot 50.
            if rows[-1]["t"] < self.rows[-1]["t"]:
                steps.append((t(rows[-1]["t"]+1), steps[-1][1]))
            if len(steps) > 1:
                self._line(steps, TEAL, px(2), role="safe")
        for _, color, dash, slot in events:
            self._line([(x(slot), y(0)), (x(slot), y(21))], color, px(1), dash)
            self._line([(t(slot), h(-.4)), (t(slot), h(10.8))], color, px(1), dash)
        self._text(x(4.25), y(10), "预热期")

    def complete(self):
        c = self.canvas
        return (len(c.find_withtag("bar")) == 10 and len(c.find_withtag("entropy")) == 2
                and all(c.find_withtag(tag) for tag in ("warm", "actual", "safe")))

    @property
    def fig(self):
        """Build a publication figure directly from the plotted data only on export."""
        return self.figure(**self.export_data())

    def export_data(self):
        if self.rows is None or self.series is None:
            raise ValueError("请等诊断和校准结果齐备后再导出。")
        dpi = 96 * round(float(self.canvas.tk.call("tk", "scaling")) * .75, 2)
        width, height = self.size
        return dict(figsize=(max(13.5, math.ceil(width/dpi)), max(7.4, math.ceil(height/dpi))),
                    rows=[{k: v if math.isfinite(v) else None for k, v in r.items()} for r in self.rows],
                    series=self.series, steps=self.steps, onset=self.onset, switch=self.switch,
                    posterior=self.posterior, peak=self.peak)

    @staticmethod
    def figure(figsize, rows, series, steps, onset, switch, posterior, peak):
        import numpy as np
        from matplotlib.figure import Figure
        fig = Figure(figsize=figsize, dpi=96)
        fig.subplots_adjust(left=.06, right=.98, bottom=.08, top=.94, wspace=.17, hspace=.4)
        bars, entropy, rate, safety = fig.subplots(2, 2).flat
        for arm, (values, sequence) in enumerate(series):
            label, color = PROBE[arm]
            bars.bar(np.arange(5)+.36*(arm-.5), values, width=.36, color=color, label=label)
            entropy.plot(range(len(sequence)), sequence, "o-", ms=4, label=label, color=color)
        bars.set(ylim=(0, 1.26), xticks=range(5), xticklabels=HYPOTHESES)
        bars.legend(ncol=2, loc="upper right")
        entropy.set(xlim=(-.05, steps+.05), xticks=range(steps+1),
                    ylim=(-.1, 2.5), xlabel="干预次数")
        entropy.grid()
        entropy.legend(ncol=2, loc="lower left", fontsize=8, frameon=True,
                       framealpha=1, edgecolor="none", facecolor=WHITE)
        x = [r["t"] for r in rows]
        def column(key):
            return np.array([r[key] for r in rows], dtype=float)
        rate.axvspan(1, 7.5, ymax=20/25.5, fc="#EAF0F5", ec="#A7B8CB", ls="--", lw=.8,
                     label=WARM+" · "+SUPPORT)
        rate.text(4.25, 10, "预热期", ha="center", va="center", color=MUTED, fontsize=8)
        rate.fill_between(x[7:], column("lo")[7:], column("hi")[7:], color=BAND, label="区间端点均值")
        rate.set_ylim(0, 25.5)
        rate.plot(x, column("actual"), color=INK, label="回执")
        rate.plot(x, column("point"), "--", color=BLUE, label="一步预测")
        rate.legend(ncol=4, loc="upper right", fontsize=8, handlelength=1.6, columnspacing=1.25,
                    frameon=True, framealpha=1, edgecolor="none", facecolor=WHITE)
        safety.step(x, column("safe"), where="post", c=TEAL, label="视野中位数")
        safety.set_ylim(-.4, 10.8)
        for axis in (safety, rate):
            axis.set(xlim=(1, 50), xlabel="时隙")
            axis.grid()
            axis.axvline(onset, c=RED, lw=1, ls=":", label="突变")
            if switch != "—":
                axis.axvline(switch, c=BLUE, lw=1, ls="--", label="规则切换")
        safety.legend(ncol=3, loc="upper right")
        for axis, title in zip((bars, entropy, rate, safety),
                               (posterior, ENTROPY, peak, HORIZON), strict=True):
            axis.set_title(title, loc="left", fontsize=10)
        return fig
