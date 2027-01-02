"""Interactive causal diagnosis, interval settlement, relay evaluation and local diagnostics."""
import os
from contextlib import closing

import numpy as np

from . import engine
from .diagnostics import readiness, recent
from .engine_controls import CONTROLLERS, archive_race, calibrated
from .engine_worker import BENCH, ROOT, Session, request
from .widgets import (BG, BLUE, INK, MUTED, PALETTE, RED, TEAL, WHITE, Page,
                      action, field, grid_table, label, line, panel, px, rich_text, set_text, toggle)


def default_archive():
    return None


projected_archive = default_archive


def save_plot(page, plot):
    from .exports import export_chart
    export_chart(page, "Diagnosis", **plot.export_data())


def entropy(weights):
    p = np.asarray(weights)
    p = p[p > 0.]
    return -float(p @ np.log2(p))


class Diagnosis(Page):
    def __init__(self, app):
        super().__init__(app)
        self.pack_propagate(False)
        self._build()

    def _build(self):
        import tkinter as tk
        from .diagnosis_plot import DiagnosisControls, DiagnosisPlot
        self.plotter = DiagnosisPlot(self)
        self.seed = tk.StringVar(self, "42")
        self.case_b = tk.StringVar(self, "B01")
        self.case_c = tk.StringVar(self, "C01")
        self.alpha = tk.StringVar(self, "0.10")
        self.live = tk.BooleanVar(self, False)
        self.plotter.controls = DiagnosisControls(self.plotter, self, self.save)
        self.probes, self.history = [], []
        self.settled = None
        self.pending = None

    def enter(self):
        if not self.history and not self.working:
            self.run_all()
            if self.history:
                # Complete the initial geometry and redisplay in the same
                # navigation turn. Do not dispatch any nested input events.
                self.update_idletasks()

    def leave(self):
        if self.pending:
            self.after_cancel(self.pending)
            self.pending = None

    def settings(self):
        return (self.case_b.get(), self.case_c.get(), int(self.seed.get()),
                float(self.alpha.get()), self.live.get())

    def run_all(self):
        if not self.plotter.controls.end_edit():
            return
        self.leave()
        settings = self.settings()
        b, c, seed, alpha, live = settings
        self.settled = None

        if (b, c, seed, alpha, live) == ("B01", "C01", 42, .1, False):
            try:
                pair = projected_archive()
            except (ValueError, OSError):
                # Route errors through the same visible, cancellable job path.
                pair = None
            if pair is not None:
                self.app.cancel(self, silent=True)
                self.probes, self.b = pair[0], b
                self.show_probe(len(self.probes))
                self.show_evolution(c, pair[1])
                self.settled = settings, pair[1]
                return

        def compute():
            if (b, c, seed, alpha, live) == ("B01", "C01", 42, .1, False):
                pair = default_archive()
                if pair:
                    yield "probe", pair[0]
                    yield "aci", pair[1]
                    return
            yield "probe", list(engine.probe(b, seed))
            yield "aci", calibrated(c, seed, alpha, live)

        def receive(item):
            key, data = item
            if key == "probe":
                self.probes = data
                self.b = b
                self.show_probe(len(data))
            else:
                self.show_evolution(c, data)
                self.settled = settings, data

        self.run("主动探测与 ACI 结算", compute, receive, stream=True)

    def ready(self):
        if self.working or not self.settled or self.settled[0] != self.settings():
            self.app.info("请完成当前参数的探测与校准后再导出。", RED)
            return False
        return True

    def save(self):
        if self.ready():
            save_plot(self, self.plotter)

    def save_csv(self):
        from .exports import diagnosis_csv, export
        if self.ready():
            settings, data = self.settled
            export(self, "Diagnosis.csv", lambda path: diagnosis_csv(path, settings, self.probes, data))

    def replay(self):
        if self.probes:
            self.leave()
            self.show_probe(0, replay=True)

    def show_probe(self, count, replay=False):
        prior = [1/5]*5
        row = self.probes[count-1] if count else None
        series = [(row[key] if row else prior,
                   [entropy(prior)] + [entropy(r[key]) for r in self.probes[:count]])
                  for key in ("posterior", "passive")]
        self.plotter.update_probe(self.b, len(self.probes), series)
        self.plotter.message("progress", f"{self.b}  ·  {count} 步")
        status = (f"{row['probe']}    JSD {row['jsd']:.5g} bit    {row['status']}"
                  if row else "均匀先验 · 五种机理各占 20%")
        self.plotter.message("probe_status", status)
        if replay and count < len(self.probes):
            self.pending = self.after(850, self.show_probe, count+1, True)
        else:
            self.pending = None

    def show_evolution(self, scenario, data):
        self.history = rows = data["rows"]
        sent = next((r["t"] for r in rows if r["dispatch"]), "—")
        switch = next((r["t"] for r in rows if r["switch"]), "—")
        summary = (f"{scenario}   {data['origin']}   α = {data['alpha']:.2f}    "
                   f"到期覆盖 {data['hits']:,}/{data['due']:,} = {data['hits']/data['due']:.2%}"
                   f"   ·   派发 {sent}   /   切换 {switch}   ·   经验覆盖不保证跨突变条件覆盖")
        self.plotter.message("summary", summary)
        self.plotter.update_evolution(scenario, rows, data["onset"], switch)

    def test(self):
        self.show_probe(0)
        self.show_probe(len(self.probes))
        if len(self.history) != 50 or not self.plotter.complete():
            raise RuntimeError("Diagnosis charts failed")


RACE_COLUMNS = (("method", "控制器", 150), ("urllc", "URLLC %", 78), ("mmtc", "mMTC %", 80),
                ("embb", "eMBB %", 78), ("msr", "MSR %", 75), ("ms", "最大决策 ms", 103),
                ("checked", "核算流时隙", 102), ("differences", "差异", 50))
MODES = {"并行链路": "parallel", "共享空口": "airtime"}
COLORS = dict(zip(CONTROLLERS.values(), ("#667C97", "#86ABA9", "#9A7250", "#6D5EAA", "#C05176",
                                        "#1D72C8", "#DB8A2E", "#26889B", "#007656"), strict=True))


class Arena(Page):
    def __init__(self, app):
        super().__init__(app)
        top = self.controls()
        self.model = field(top, "体制", "并行链路", list(MODES), 9)
        self.model.bind("<<ComboboxSelected>>", lambda _: self.select_mode())
        self.flows = field(top, "业务流", 110, [110, 115, 120], 5)
        self.seed = field(top, "种子", 42, width=7)
        action(top, "实时闭环重算", self.race, True)
        action(top, "双体制对照", self.restore)
        action(top, "导出 PNG", lambda: self.save("png"))
        action(top, "导出 CSV", lambda: self.save("csv"))
        row = self.controls()
        self.selected = {p: toggle(row, title, p not in {"B5", "B6", "risk", "direct"},
                                   enabled=p != "B5" or engine.has_b5()) for p, title in CONTROLLERS.items()}
        lower = panel(self, WHITE, 7)
        lower.pack(side="bottom", fill="x")
        summary = line(lower)
        self.clock = label(summary, "", 12, BLUE, True)
        self.clock.pack(side="right", padx=px(6))
        self.ledger = label(summary, "读取本地配对记录…", 12, MUTED, True)
        self.ledger.pack(anchor="w", pady=(0, px(4)))
        self.table = grid_table(lower, RACE_COLUMNS, height=8)
        self.table.tag_configure("leader", background="#D8F5ED", foreground="#005D4E")
        main = panel(self, WHITE, 6)
        main.pack(fill="both", expand=True, pady=(0, px(9)))
        self.chart = self.plot(main)
        self.chart.fig.subplots_adjust(left=.105, right=.985, bottom=.20, top=.76, wspace=.26)
        self.dual, self.score, self.rate = self.chart.fig.subplots(1, 3, width_ratios=(.94, 1, 1))
        self.data = None
        self.modes = {}
        self.expected = set()
        self.history, self.lines = [], {}
        self.origin = ""
        self.bind("<Configure>", self.fit_table)

    def fit_table(self, event):
        # Reserve room for nine labels in the heatmap even in a short window.
        count = min(8, max(3, (event.height - px(445)) // px(29)))
        if count != int(self.table["height"]):
            self.table.configure(height=count)

    def enter(self):
        if not self.history and not self.working:
            self.restore()

    def restore(self):
        def load(data):
            if data:
                self.data = data
                self.origin = f"封存九回合 · 种子 {data['seeds'][0]}–{data['seeds'][-1]}"
                self.modes = {key: (data["summaries"][key], hist) for key, hist in data["histories"].items()}
                self.expected = set(self.modes)
                self.select_mode()
            else:
                self.race(both=True)

        self.run("读取双体制对照", archive_race, load)

    def select_mode(self):
        if self.working:
            self.app.cancel(self, silent=True)
        mode = MODES[self.model.get()]
        if mode in self.modes:
            rows, self.history = self.modes[mode]
            self.prepare(rows)
            self.render(rows, mode)
        elif not self.working:
            self.race()

    def race(self, both=False):
        selected = [p for p, var in self.selected.items() if var.get()]
        if not selected:
            self.app.info("请先勾选至少一种控制器。", RED)
            return
        flows, seed = int(self.flows.get()), int(self.seed.get())
        chosen = MODES[self.model.get()]
        modes = [chosen] if not both else [key for key in MODES.values() if key != chosen] + [chosen]

        def stream():
            for mode in modes:
                batch = []
                # B5, the solver and all per-policy state stay out of Tk.
                with closing(Session()) as lane:
                    for t in range(1, 51):
                        snapshot = (lane.request("start_race", airtime=mode == "airtime", flows=flows,
                                                 seed=seed, selected=selected) if t == 1
                                    else lane.request("next_slot"))
                        batch.append(snapshot)
                        if t == 1 or t % 10 == 0:
                            yield mode, batch
                            batch = []

        def receive(item):
            mode, batch = item
            if batch[0]["t"] == 1:
                self.history = []
                self.prepare(batch[0]["rows"])
            self.history.extend(batch)
            rows = self.aggregate()
            self.modes[mode] = (rows, self.history)
            self.render(rows, mode)

        self.modes.clear()
        self.expected = set(modes)
        self.origin = f"实时 · {flows} 流 · 种子 {seed}"
        self.ledger.configure(text="各控制器独立初始化，正在生成同场账本…", fg=MUTED)
        self.run("实时闭环重算", stream, receive, stream=True)

    def aggregate(self):
        # Restriction starts at settlement t=20; timings cover every call.
        period = self.history[19:] or self.history
        result = []
        for i, current in enumerate(self.history[-1]["rows"]):
            row = dict(current)
            for metric in ("msr", "urllc", "mmtc", "embb"):
                row[metric] = float(np.mean([entry["rows"][i][metric] for entry in period]))
            row["ms"] = max(entry["rows"][i]["ms"] for entry in self.history)
            result.append(row)
        return result

    @staticmethod
    def _curves(rows, score, rate):
        lines = {}
        for ax, title in [(score, "总体达标率 MSR (%)"), (rate, "达标业务吞吐量 (Mb/s)")]:
            ax.clear()
            ax.grid()
            ax.axvline(20, c=RED, lw=1, ls=":")
            ax.set(xlim=(1, 50), xlabel="时隙    /    红线为带宽收缩")
            ax.set_title(title, loc="left", fontsize=9)
        score.set_ylim(0, 104)
        for line_index, row in enumerate(rows):
            name = row["method"]
            lines[name] = [ax.plot([], [], color=COLORS[name],
                                  label=name.replace("AW-QoS-", ""),
                                  ls=("-", "--", "-.", ":")[line_index % 4],
                                  zorder=8 if name == "AW-QoS-Regime" else 3,
                                  lw=2.1 if name == "AW-QoS-Regime" else 1.35)[0]
                           for ax in (score, rate)]
        return lines

    def prepare(self, rows):
        self.lines = self._curves(rows, self.score, self.rate)
        for legend in list(self.chart.fig.legends):
            legend.remove()
        handles, names = self.score.get_legend_handles_labels()
        self.chart.fig.legend(handles, names, ncol=len(names), loc="upper center",
                              bbox_to_anchor=(.02, .995, .96, 0), mode="expand", borderaxespad=0,
                              handletextpad=.45, fontsize=8.5, labelspacing=.3,
                              handlelength=2.2, columnspacing=.7)

    @staticmethod
    def _paint(rows, history, lines, rate, ax, title):
        x = [s["t"] for s in history]
        for i, row in enumerate(rows):
            name = row["method"]
            for key, curve in zip(("msr", "throughput"), lines[name]):
                curve.set_data(x, [s["rows"][i][key] for s in history])
        ranking = sorted(rows, key=lambda r: -r["msr"])
        rate.set_autoscaley_on(True)
        rate.relim()
        rate.autoscale_view(scalex=False)
        rate.set_ylim(bottom=0)
        ax.clear()
        index = ranking
        tags = [r["method"].replace("AW-QoS-", "") for r in index]
        metrics = ("urllc", "mmtc", "embb", "msr")
        matrix = np.array([[r[k] for k in metrics] for r in index])
        ax.imshow(matrix, vmin=0, vmax=100, cmap="GnBu", aspect="auto", interpolation="nearest")
        for i, rec in enumerate(index):
            for j, value in enumerate(matrix[i]):
                ax.text(j, i, f"{value:.1f}", va="center", ha="center", fontsize=9,
                        color="white" if value > 65 else INK)
        ax.set_yticks(range(len(index)), tags, fontsize=9)
        for tick, rec in zip(ax.get_yticklabels(), index):
            tick.set_color(COLORS[rec["method"]])
        ax.set_xticks(range(4), ("URLLC", "mMTC", "eMBB", "MSR"), fontsize=8.5)
        ax.set_title(f"{title}  /  分业务达标率 (%)", loc="left", fontsize=9)
        return ranking

    def render(self, rows, mode):
        t = self.history[-1]["t"]
        title = "并行链路" if mode == "parallel" else "共享空口"
        self.clock.configure(text=f"{self.origin}  ·  {title}  ·  {t:02d} / 50")
        self.table.delete(*self.table.get_children())
        ranking = self._paint(rows, self.history, self.lines, self.rate, self.dual, title)
        for i, row in enumerate(ranking):
            name = row["method"]
            tag = "bad" if row["differences"] else "leader" if name == "AW-QoS-Regime" else "odd" if i % 2 else ""
            self.table.insert("", "end", values=[row[k] if k in {"method", "differences", "checked"}
                                                else f"{row[k]:.3f}" for k, *_ in RACE_COLUMNS], tags=(tag,))
        delta, checks = sum(r["differences"] for r in rows), sum(r["checked"] for r in rows)
        interval = "收缩后均值" if t >= 20 else "收缩前均值"
        self.ledger.configure(text=f"{interval}   ·   全程 FIFO {checks:,} 流时隙    "
                              f"差异 {delta}   ·   全程最大耗时   ·   MSR 降序",
                              fg=TEAL if not delta else RED)
        self.chart.draw()

    def save(self, suffix):
        from .exports import arena_csv, export, export_chart
        if (self.working or not self.modes or self.modes.keys() != self.expected or
                any([s["t"] for s in history] != list(range(1, 51)) for _, history in self.modes.values())):
            self.app.info("请等待当前对照中的所有策略完成 50 槽结算。", RED)
            return
        if suffix == "png":
            export_chart(self, "Arena", origin=self.origin, modes=self.modes)
        else:
            export(self, "Arena.csv", lambda path: arena_csv(path, self.origin, self.modes))

    @staticmethod
    def png(path, origin, modes):
        from matplotlib.figure import Figure
        # The export gets its own axes. Changing the displayed mode or redrawing
        # the live chart during a file dialog must not modify a running trial.
        n = len(modes)
        fig = Figure(figsize=(11.7, 2.85*n + .52), dpi=320)
        axes = fig.subplots(n, 3, squeeze=False, width_ratios=(.94, 1, 1))
        fig.subplots_adjust(left=.084, right=.985, top=1-.87/fig.get_figheight(),
                            bottom=.52/fig.get_figheight(), hspace=.48, wspace=.25)
        for (dual, score, rate), (title, mode) in zip(
                axes, ((k, m) for k, m in MODES.items() if m in modes), strict=True):
            rows, history = modes[mode]
            lines = Arena._curves(rows, score, rate)
            Arena._paint(rows, history, lines, rate, dual, title)
        fig.suptitle(f"{origin}    /    热图为第 20–50 槽均值", fontsize=10)
        handles, names = axes[0, 1].get_legend_handles_labels()
        fig.legend(handles, names, ncol=len(names), loc="upper center", mode="expand",
                   bbox_to_anchor=(.025, 1-.27/fig.get_figheight(), .95, 0), fontsize=8)
        fig.savefig(path, dpi=320, format="png")

    def test(self):
        if self.ledger["fg"] != TEAL or len(self.history) != 50 or len(self.modes) != 2:
            raise RuntimeError("Incomplete paired relay settlement")
        self.model.current(1)
        self.select_mode()
        self.model.current(0)
        self.select_mode()


class Health(Page):
    def __init__(self, app):
        super().__init__(app)
        top = self.controls()
        action(top, "轻量体检", self.check, True)
        action(top, "运行健康自检", lambda: self.run("健康自检", lambda: request("health"), self.render))
        action(top, "离线冒烟测试", lambda: self.run("冒烟测试", lambda: request("gate"), self.render))
        action(top, "运行日志", self.logs)
        action(top, "项目说明", lambda: self.open_path(ROOT / "README.md"))
        action(top, "许可条款", lambda: self.open_path(ROOT / "LICENSE"))
        action(top, "依赖清单", lambda: self.open_path(ROOT / "requirements.txt"))
        action(top, "配置目录", lambda: self.open_path(ROOT / "configs"))
        action(top, "场景目录", lambda: self.open_path(ROOT / "truth_bench" / "scenarios"))
        for button in top.winfo_children():
            button.configure(padx=px(7))
        self.badge = label(top, "体检中", 13, MUTED, True)
        self.badge.pack(side="right", padx=px(12))
        self.monitor = label(self, "", 13, BLUE, True)
        self.monitor.pack(fill="x", pady=(0, px(10)))
        self.pending = None
        self.cards = {}
        band = line(self, BG)
        for i, name in enumerate(("解释器", "符号引擎", "电源", "运行设备", "桌面入口", "场景清单")):
            band.columnconfigure(i, weight=1, uniform="condition")
            card = label(band, name + "  ·  待查", 13, INK, True)
            card.configure(bg=WHITE, pady=px(10))
            card.grid(row=0, column=i, sticky="ew", padx=(px(5) if i else 0, 0), pady=(0, px(9)))
            self.cards[name] = card
        left, right = self.split(.65)
        label(left, "汇报路线   /   10:00", 16, INK, True).pack(anchor="w")
        steps = [
            ("00:00", "科研总览", "固定分母，比较预测误差。"),
            ("01:30", "三维推演", "观察带宽突变与时延分层。"),
            ("03:30", "规则验证", "检查反例、并发超售与修补。"),
            ("05:00", "诊断与演化", "比较干预熵和有效视野。"),
            ("06:30", "切片调度", "切换射频体制并重算。"),
            ("09:00", "系统自检", "核对本地资产与证据。"),
        ]
        for i, (time, title, desc) in enumerate(steps):
            item = line(left, pad=6)
            action(item, time, lambda index=i: app.show(index))
            info = panel(item)
            info.pack(side="left", padx=px(9))
            label(info, title, 13, INK, True).pack(anchor="w")
            label(info, desc, 12, MUTED).pack(anchor="w")
        label(right, "本机检查记录    /    仅显示已完成项", 16, INK, True).pack(anchor="w")
        self.output = rich_text(right, read_only=True)
        self.output.tag_configure("good", foreground=TEAL)
        self.output.tag_configure("bad", foreground=RED)
        self.records = {}

    def enter(self):
        if self.pending is None:
            self.observe()
        if not self.records and not self.working:
            self.check()

    def leave(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
            self.pending = None

    def observe(self):
        import psutil
        ui = psutil.Process()
        tree = [ui, *ui.children(recursive=True)]
        total = 0
        for p in tree:
            try:
                total += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        self.monitor.configure(text=f"界面 RSS  {ui.memory_info().rss/1e6:.1f} MB     ·     "
                               f"界面及子进程  {len(tree)} 个     ·     合计 RSS  {total/1e6:.1f} MB")
        self.pending = self.after(1000, self.observe)

    def open_path(self, path):
        if path.exists():
            os.startfile(path)
        else:
            self.app.info("当前安装未附带该项。", RED)

    def check(self):
        def collect(entry):
            name, value = entry
            self.records[name] = value
            good = value.startswith("OK")
            self.cards[name].configure(text=name + ("  ·  通过" if good else "  ·  核查"),
                                       bg="#D8F5ED" if good else "#FFE5E8", fg=TEAL if good else RED)
            self.render(self.records)
        self.records = {}
        for name, card in self.cards.items():
            card.configure(text=name + "  ·  待查", bg=WHITE, fg=MUTED)
        self.run("轻量体检", readiness, collect, stream=True, delay=1)

    def logs(self):
        self.app.cancel(self, silent=True)
        set_text(self.output, recent())
        self.badge.configure(text="本次会话 · 最新在上", fg=BLUE)

    def render(self, records):
        passed = sum(s.startswith("OK") for s in records.values())
        self.badge.configure(text=f"{passed} / {len(records)} 通过",
                             fg=TEAL if passed == len(records) else RED)
        set_text(self.output, "\n\n".join(f"{k}\n{v}" for k, v in records.items()))
        count = 1
        for k, v in records.items():
            self.output.tag_add("good" if v.startswith("OK") else "bad", f"{count}.0", f"{count+1}.end")
            count += 3 + v.count("\n")

    def test(self):
        if len(self.records) != 6 or not all(self.records[k].startswith("OK") for k in ("解释器", "符号引擎")):
            raise RuntimeError(str(self.records))
        self.logs()
        if not self.output.get("1.0", "end").strip():
            raise RuntimeError("No application log")
        self.render(self.records)
