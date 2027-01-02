"""Shared visual vocabulary. All Tk and TkAgg access stays on the main thread."""
import tkinter as tk
from tkinter import ttk, font as tkfont

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

NAV, INK, MUTED, BLUE = "#09223E", "#122F50", "#526D87", "#1764CA"
BG, WHITE, EDGE, AQUA = "#EFF4F9", "#FFFFFF", "#DBE5EE", "#60E2CC"
TEAL, RED, AMBER, LITE = "#008778", "#B32E46", "#D27D17", "#DFEFFD"
PALETTE = (BLUE, TEAL, "#E6902D", "#7550C4", "#CA466E")
SCALE = 1.
FAMILY = "Microsoft YaHei UI"


def px(value):
    return max(1, round(value * SCALE))


def font(size=13, bold=False, family=None):
    return (family or FAMILY, -px(size), "bold" if bold else "normal")


def theme(root, *, testing=False):
    global SCALE, FAMILY
    SCALE = max(0.8, min(root.winfo_fpixels("1i") / 96, root.winfo_screenwidth() / 1170,
                         root.winfo_screenheight() / 715))
    if testing:
        SCALE = min(SCALE, 1.2)
    if FAMILY not in tkfont.families(root):
        FAMILY = "TkDefaultFont"
    root.configure(bg=BG)
    root.option_add("*Font", font())
    root.option_add("*TCombobox*Listbox.font", font())
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=font(), foreground=INK)
    style.configure("TCombobox", arrowsize=px(14), padding=px(5), bordercolor=EDGE,
                    lightcolor=WHITE, darkcolor=WHITE, arrowcolor=BLUE)
    style.map("TCombobox", fieldbackground=[("readonly", WHITE)],
              selectbackground=[("readonly", WHITE)], selectforeground=[("readonly", INK)])
    style.configure("TEntry", padding=px(5), bordercolor=EDGE, lightcolor=WHITE, darkcolor=WHITE)
    style.configure("Treeview", font=font(12), background=WHITE, fieldbackground=WHITE,
                    rowheight=px(29), borderwidth=0)
    style.configure("Treeview.Heading", background=BG, foreground=MUTED,
                    font=font(12, True), padding=px(5), relief="flat")
    style.map("Treeview", background=[("selected", LITE)], foreground=[("selected", BLUE)])
    style.configure("Horizontal.TProgressbar", troughcolor=BG, background=BLUE,
                    borderwidth=0, lightcolor=BLUE, darkcolor=BLUE)
    chart_style()


def chart_style():
    # Matplotlib may be used elsewhere in the host process. Limit these settings
    # to the Studio application during its lifetime.
    mpl.rcParams.update({"font.family": [FAMILY, "DejaVu Sans"], "font.size": 8.5,
                         "text.color": INK, "axes.labelcolor": MUTED,
                         "axes.edgecolor": EDGE, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "grid.color": EDGE, "grid.linewidth": .6,
                         "legend.frameon": False, "legend.fontsize": 8,
                         "text.parse_math": False})


def panel(parent, color=WHITE, pad=0):
    return tk.Frame(parent, bg=color, padx=px(pad) if pad else 0, pady=px(pad) if pad else 0)


def line(parent, bg=None, pad=0):
    box = panel(parent, bg or parent["bg"], pad)
    box.pack(fill="x")
    return box


def label(parent, text="", size=13, color=INK, bold=False, **kwargs):
    return tk.Label(parent, text=text, font=font(size, bold), fg=color,
                    bg=parent["bg"], padx=0, pady=0, **kwargs)


def action(parent, text, command, primary=False, side="left", *, fg=None):
    style = (WHITE, BLUE, "#1155A9") if primary else (BLUE, "#E6F0FB", "#CFE6FC")
    button = tk.Button(parent, text=text, command=command, font=font(12, True),
                       bg=style[1], fg=fg or style[0], relief="flat", bd=0,
                       cursor="hand2", padx=px(12), pady=px(7), overrelief="flat",
                       activebackground=style[2], activeforeground=fg or style[0])
    button.pack(side=side, padx=px(3))
    button.bind("<Enter>", lambda _: button.configure(bg=style[2]))
    button.bind("<Leave>", lambda _: button.configure(bg=style[1]))
    return button


def field(parent, title, default, values=None, width=7):
    if title:
        label(parent, title, 12, MUTED).pack(side="left", padx=(px(8), px(4)))
    if values:
        widget = ttk.Combobox(parent, width=width, values=values, state="readonly")
        widget.set(default)
    else:
        widget = ttk.Entry(parent, width=width)
        widget.insert(0, str(default))
    widget.pack(side="left", padx=(0, px(5)))
    return widget


def toggle(parent, title, default=False, enabled=True):
    var = tk.BooleanVar(value=default)
    button = tk.Checkbutton(parent, text=title, variable=var, bg=parent["bg"], fg=INK,
                            font=font(12), activebackground=parent["bg"], cursor="hand2",
                            state="normal" if enabled else "disabled")
    button.pack(side="left", padx=px(5))
    return var


def grid_table(parent, columns, height=5):
    box = panel(parent)
    box.pack(fill="both", expand=True)
    table = ttk.Treeview(box, columns=[k for k, _, _ in columns], show="headings",
                         selectmode="browse", height=height)
    for key, title, width in columns:
        table.column(key, width=px(width), minwidth=px(width * .68), anchor="w")
        table.heading(key, text=title, anchor="w")
    bar = ttk.Scrollbar(box, orient="vertical", command=table.yview)
    xbar = ttk.Scrollbar(box, orient="horizontal", command=table.xview)
    table.configure(yscrollcommand=bar.set, xscrollcommand=xbar.set)
    xbar.pack(side="bottom", fill="x")
    bar.pack(side="right", fill="y")
    table.pack(fill="both", expand=True)
    table.tag_configure("odd", background="#F5F9FD")
    table.tag_configure("good", foreground=TEAL)
    table.tag_configure("bad", foreground=RED)
    return table


def rich_text(parent, *, read_only=False):
    box = panel(parent)
    box.pack(fill="both", expand=True)
    text = tk.Text(box, height=3, width=8, padx=px(10), pady=px(8), spacing1=px(2),
                   font=font(13, family="Consolas"), bg="#F5F9FD", fg=INK, relief="flat",
                   undo=not read_only, wrap="word" if read_only else "char", bd=0, insertbackground=BLUE)
    if read_only:
        text.config(state="disabled")
    scroll = ttk.Scrollbar(box, orient="vertical", command=text.yview)
    text.config(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    text.pack(fill="both", expand=True)
    return text


def set_text(widget, text):
    old = widget["state"]
    widget.config(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", text)
    widget.see("1.0")
    widget.config(state=old)


def cards(parent, titles):
    row = line(parent, BG)
    cells = []
    for i, name in enumerate(titles):
        row.columnconfigure(i, weight=1, uniform="card")
        block = panel(row, WHITE, 10)
        block.grid(row=0, column=i, sticky="ew", padx=(px(8) if i else 0, 0), pady=(0, px(9)))
        label(block, name, 12, MUTED).pack(anchor="w")
        val = label(block, "—", 15 if len(titles) > 4 else 20, PALETTE[i % len(PALETTE)], True)
        val.pack(anchor="w")
        cells.append(val)
    return cells


class StudioCanvas(FigureCanvasTkAgg):
    """A queued Configure must not redraw a page after navigation hid it."""
    suspended = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.get_tk_widget().bind("<Map>", lambda _: self.draw_idle(), add="+")

    def draw_idle(self):
        if not self.suspended and self.get_tk_widget().winfo_ismapped():
            super().draw_idle()

    def resize(self, event):
        if self.suspended:
            self.pending_size = event
        else:
            super().resize(event)


class Plot:
    def __init__(self, parent, toolbar=False):
        # TkAgg applies the window's device-pixel ratio when mapping the widget.
        self.fig = Figure(figsize=(4, 2.6), dpi=96)
        self.canvas = StudioCanvas(self.fig, master=parent)
        if toolbar:
            self.bar = NavigationToolbar2Tk(self.canvas, parent, pack_toolbar=False)
            self.bar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw(self):
        if not getattr(self, "suspended", False):
            self.canvas.draw_idle()

    def suspend(self):
        """Retain the artists, release full-resolution buffers while a page is hidden."""
        self.suspended = True
        canvas = self.canvas
        canvas.suspended = True
        if canvas._idle_draw_id:
            canvas.get_tk_widget().after_cancel(canvas._idle_draw_id)
            canvas._idle_draw_id = None
        canvas._tkphoto.configure(width=1, height=1)
        canvas.renderer = None
        canvas._lastKey = None

    def resume(self):
        if getattr(self, "suspended", False):
            self.suspended = False
            self.canvas.suspended = False
            widget = self.canvas.get_tk_widget()
            if getattr(self.canvas, "pending_size", None) is not None:
                self.canvas.resize(self.canvas.pending_size)
                self.canvas.pending_size = None
            else:
                self.canvas._tkphoto.configure(width=widget.winfo_width(), height=widget.winfo_height())
            self.draw()


class Page(tk.Frame):
    def __init__(self, app):
        super().__init__(app.body, bg=BG)
        self.app = app
        self.plots = []

    def plot(self, parent, toolbar=False):
        item = Plot(parent, toolbar)
        self.plots.append(item)
        return item

    def controls(self):
        box = panel(self, WHITE, 8)
        box.pack(fill="x", pady=(0, px(9)))
        return box

    @property
    def working(self):
        return self in self.app.jobs

    def run(self, name, fn, receive, **kwargs):
        return self.app.run(self, name, fn, receive, **kwargs)

    def enter(self):
        pass

    def leave(self):
        pass

    def close(self):
        self.leave()

    def test(self):
        raise NotImplementedError

    def split(self, ratio=1):
        pair = panel(self, BG)
        pair.pack(fill="both", expand=True)
        pair.rowconfigure(0, weight=1)
        columns = []
        for i, weight in enumerate((ratio, 1)):
            pair.columnconfigure(i, weight=round(100 * weight), uniform="sides")
            card = panel(pair, WHITE, 10)
            card.grid(row=0, column=i, sticky="nsew", padx=(px(9) if i else 0, 0))
            columns.append(card)
        return columns
