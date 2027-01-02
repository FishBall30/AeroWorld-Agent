"""Browse local evidence or a newly evaluated scenario without merging populations."""
import csv
from collections import defaultdict
from statistics import fmean
from pathlib import Path
from tkinter import filedialog
import tkinter as tk

from . import engine
from .widgets import (BLUE, INK, MUTED, RED, TEAL, WHITE,
                      Page, action, cards, field, font, grid_table, label, px)

COLUMNS = (("method", "方法", 160), ("value", "测量值", 82), ("unit", "单位", 55))
METHODS = {
    "full": "完整模型 Full", "B1": "零样本 B1", "B2": "反思修补 B2", "B3": "世界编码 B3",
    "B4": "模型适配 B4", "B5": "图神经网络 B5", "B6": "标称物理 B6", "B7": "云端生成 B7",
    "B5_proj": "投影修正 B5", "A1": "搜索消融 A1", "A2": "证明消融 A2", "A3": "压力测试消融 A3",
    "A4": "主动探测消融 A4", "A5": "观测压缩消融 A5", "A6": "在线修补消融 A6",
    "TruthBench": "真值 TruthBench", "Compiled": "编译模型 AeroWorld", "static": "静态切片 Static",
    "AW-QoS-Risk": "风险控制 AW-QoS-Risk", "AW-QoS-Pareto": "突发保护 AW-QoS-Pareto",
    "AW-QoS-Pareto-DirectFirst": "优先直连 DirectFirst", "AW-QoS-Unified": "统一分配 AW-QoS-Unified",
    "AW-QoS-Regime": "体制感知 AW-QoS-Regime", "No-LLM-Heuristic": "字面编辑 Heuristic",
    **{f"{key}-{size}-CEGIS": f"{name} {size} CEGIS" for size in ("3B", "7B")
       for key, name in (("Base", "基础模型"), ("Adapted", "适配模型"))}
}
METRICS = {
    "nrmse_50": "50 步预测误差 E₅₀", "nrmse_10": "10 步预测误差 E₁₀",
    "compile_rate": "编译成功率", "z3_pass_rate": "Z3 证明通过率", "cvr_pct": "含地形全量违约率 CVR",
    "obs_leakage_pct": "观测越权率", "crps_50": "流速率概率评分 CRPS",
    "causal_id_acc": "根因识别准确率", "probe_steps": "干预次数", "ood_recovery_steps": "突变恢复时间",
    "conformal_coverage": "共形区间覆盖率", "obs_bytes_ratio": "消息字节比", "token_cost_usd": "标价成本",
    "wall_time_s": "总耗时", "sim_speedup_x": "仿真速度比", "speedup": "仿真速度比",
    "URLLC": "紧急业务 URLLC", "mMTC": "机器通信 mMTC", "eMBB": "增强宽带 eMBB", "msr": "总体业务达标率 MSR",
}
UNITS = {"fraction": "%", "ratio": "比值", "dimensionless": "无量纲", "x": "×", "slots": "时隙",
         "queries/trial": "次/回合", "": "无量纲", "USD": "美元"}
SCOPES = {"C 组 · 极端扰动均值": "C", "全部 20 场景均值": "", "A 组 · 常规均值": "A", "B 组 · 诊断均值": "B"}


def display_row(row):
    detail = row["detail"]
    for old, new in (("build", "合成"), ("repair", "修复"), ("step_physics", "物理层"),
                     ("step_comm", "通信层"), ("step_mission", "任务层"), ("filter_observation", "观测层")):
        detail = detail.replace(old, new)
    scale = .001 if row["metric"] in ("nrmse_10", "nrmse_50") else 1.
    return dict(row, method=METHODS.get(row["method"], row["method"]),
                metric=METRICS.get(row["metric"], row["metric"]),
                scenario=row["scenario"].replace("zero_shot", "零样本").replace("calibrated", "校准"),
                unit=UNITS.get(row["unit"], row["unit"]), detail=detail,
                value=row["value"]*scale*(100 if row["unit"] == "fraction" else 1))


def group_rows(rows, scope):
    if scope not in SCOPES:
        return [r for r in rows if r["scenario"] == scope]
    scenarios = {s for s in engine.SCENARIOS if s.startswith(SCOPES[scope])}
    groups = defaultdict(list)
    for row in rows:
        if row["scenario"] in scenarios:
            groups[row["method"], row["metric"]].append(row)
    result = []
    for records in groups.values():
        # Do not report a partial panel as a population mean.
        if {r["scenario"] for r in records} == scenarios:
            result.append(dict(records[0], scenario=scope, value=fmean(r["value"] for r in records),
                               detail=f"{len(scenarios)} 个场景等权，每场景先取三个种子的均值。"))
    return result


def architecture(canvas, event):
    canvas.delete("all")
    w, h = event.width, event.height
    colors = (BLUE, BLUE, BLUE, TEAL, TEAL)
    names = ("任务分解", "规则合成", "形式验证", "因果探测", "在线演化")
    labels = ("Decomposition", "Synthesis", "Verification", "Probing", "Adaptation")
    nodes = [(w * (i + .5) / 5, h * .49) for i in range(5)]
    dx, dy = w * .086, px(24)
    for i, (x, y) in enumerate(nodes):
        canvas.create_rectangle(x - dx, y - dy, x + dx, y + dy,
                                fill="#ECF4FF" if i < 3 else "#E6F7F4", outline="")
        canvas.create_text(x, y - px(8), text=f"0{i+1}   {names[i]}", fill=colors[i],
                           font=font(14, True))
        canvas.create_text(x, y + px(10), text=labels[i], fill=MUTED, font=font(11))
        if i:
            canvas.create_line(nodes[i - 1][0] + dx, y, x - dx, y, fill="#6E8FAF",
                               width=px(2), arrow="last")
    for start, end, sign, color, title in ((2, 1, -1, BLUE, "反例反馈"),
                                           (4, 2, 1, TEAL, "回放与再验证")):
        x, y = nodes[start]
        x2 = nodes[end][0]
        edge, track = y + sign * dy, y + sign * (dy + px(14))
        canvas.create_line(x, edge, x, track, x2, track, x2, edge, fill=color,
                           arrow="last", width=px(1))
        canvas.create_rectangle((x + x2) / 2 - px(51), track - px(8),
                                (x + x2) / 2 + px(51), track + px(8), fill=WHITE, outline="")
        canvas.create_text((x + x2) / 2, track, text=title, fill=color, font=font(11, True))


def export_csv(path, rows):
    keys = ["category", "scenario", "method", "metric", "value", "unit", "detail"]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        for row in rows:
            values = [row[key] for key in keys]
            writer.writerow(["'" + x if isinstance(x, str) and x.lstrip().startswith(
                ("=", "+", "-", "@")) else x for x in values])


def selected_rows(rows, category, query):
    words = query.casefold().split()
    return [row for row in rows if (category == "全部" or category == row["category"])
            and all(term in " ".join(map(str, row.values())).casefold() for term in words)]


def comparable(rows, selected):
    return [r for r in rows if all(r[k] == selected[k] for k in ("category", "scenario",
                                                                "metric", "unit"))]


class Overview(Page):
    def __init__(self, app):
        super().__init__(app)
        self.rows, self.filtered, self.loaded = [], [], False
        self.summary = cards(self, ("主表 E₅₀ 较神经基线 B5", "双口径 Holm 显著", "可观测违约 / 越权",
                                    "并行 / 共享 MSR 峰值", "字面编辑 → 适配 7B", "A06 单线程加速"))
        diagram = tk.Canvas(self, bg=WHITE, highlightthickness=0, height=px(99))
        diagram.pack(fill="x", pady=(0, px(9)))
        diagram.bind("<Configure>", lambda e: architecture(diagram, e))
        top = self.controls()
        self.group = field(top, "类别", "场景评测", ["场景评测"], 9)
        self.scope = field(top, "范围", next(iter(SCOPES)), list(SCOPES), 22)
        self.metric = field(top, "指标", METRICS["nrmse_50"], list(METRICS.values()), 22)
        self.scale = field(top, "坐标", "线性", ["线性", "对数"], 5)
        for widget, command in ((self.group, self.select_group), (self.scope, self.select_scope),
                                (self.metric, self.filter), (self.scale, self.compare)):
            widget.bind("<<ComboboxSelected>>", lambda _, fn=command: fn())
        top = self.controls()
        self.scenario = field(top, "即时场景", "C01", engine.SCENARIOS, 5)
        self.seed = field(top, "种子", 42, width=7)
        action(top, "即时评测", self.live, True)
        action(top, "读取归档", self.archive)
        action(top, "导出 PNG", lambda: self.save("png"), side="right")
        action(top, "导出 CSV", lambda: self.save("csv"), side="right")
        left, right = self.split(1.55)
        self.origin = label(left, "正在读取本机记录…", 13, INK, True)
        self.origin.pack(anchor="w")
        self.chart = self.plot(left)
        self.axis = self.chart.fig.subplots()
        self.detail = label(right, "", 12, MUTED, anchor="w", justify="left", wraplength=px(348))
        self.detail.pack(fill="x", side="bottom", pady=(px(5), 0))
        self.table = grid_table(right, COLUMNS, 4)
        self.table.bind("<<TreeviewSelect>>", lambda _: self.compare())

    def enter(self):
        if self.loaded:
            self.after_idle(self.app.schedule_preload)
        elif not self.working:
            self.archive()

    def archive(self):
        def load():
            rows = engine.results()
            if rows:
                return rows, "本机归档", engine.headlines()
            return engine.live_results("C01", 42), "纯源码 · 即时评测 C01 / 42", None

        self.run("读取本机实验归档", load, lambda data: self.load(*data))

    def live(self):
        case, seed = self.scenario.get(), int(self.seed.get())
        self.run(f"即时同场评测 · {case} · 种子 {seed}", lambda: engine.live_results(case, seed),
                 lambda rows: self.load(rows, f"即时评测 · {case} · 种子 {seed}", None))

    def load(self, rows, origin, summary):
        self.loaded, self.rows = True, [display_row(r) for r in rows]
        categories = sorted({r["category"] for r in self.rows})
        self.group.configure(values=categories)
        self.group.set("场景评测" if "场景评测" in categories else categories[0])
        self.origin.configure(text=origin + "   /   " + ("封存结果" if summary else "50 槽同场对照"))
        if summary and rows:
            formal = [r for r in rows if r["category"] == "场景评测" and r["metric"] == "nrmse_50"]
            def avg(name, group=""):
                return fmean(r["value"] for r in formal if r["method"] == name
                             and r["scenario"].startswith(group)) / 1000
            if formal:
                self.origin.configure(text=f"主表 E₅₀   完整模型 {avg('full'):,.2f}  /  B5 {avg('B5'):,.2f}"
                                      f"    ·    C 组较 B6 {avg('full','C')/avg('B6','C')-1:+.2%}")
        if summary:
            for card, text in zip(self.summary, summary, strict=True):
                card.configure(text=text)
        elif self.summary[0]["text"] == "—":
            for card in self.summary:
                card.configure(text="未附归档")
        self.select_group()
        # The plot has queued draw_idle. A hidden overview cannot arm warm-up.
        self.after_idle(self.app.schedule_preload)

    def select_group(self):
        group = self.group.get()
        rows = [r for r in self.rows if r["category"] == group]
        options = sorted({r["scenario"] for r in rows})
        if group == "场景评测":
            options = list(SCOPES) + options
        elif group in ("并行链路", "共享空口"):
            options.reverse()
        self.scope.configure(values=options)
        self.scope.current(0)
        self.select_scope()

    def select_scope(self):
        rows = [r for r in self.rows if r["category"] == self.group.get()]
        self.visible = group_rows(rows, self.scope.get())
        metrics = sorted({r["metric"] for r in self.visible})
        if metrics:
            self.metric.configure(values=metrics)
            if self.metric.get() not in metrics:
                self.metric.set(next((key for key in (METRICS["nrmse_50"], METRICS["msr"], "吞吐量")
                                      if key in metrics), metrics[0]))
        self.filter()

    def filter(self):
        self.filtered = [r for r in self.visible if r["metric"] == self.metric.get()]
        self.table.delete(*self.table.get_children())
        for i, r in enumerate(self.filtered):
            self.table.insert("", "end", iid=str(i),
                              values=[r[k] if k != "value" else f"{r[k]:.6g}" for k, *_ in COLUMNS],
                              tags=("odd",) if i % 2 else ())
        if self.filtered:
            self.table.selection_set("0")
            self.table.see("0")
        self.compare()

    def compare(self):
        if not self.filtered:
            return
        indices = self.table.selection()
        row = self.filtered[int(indices[0])] if indices else self.filtered[0]
        self.detail.configure(text=f"{row['method']} · {row['value']:.7g} {row['unit']}\n{row['detail']}")
        ax = self.axis
        ax.clear()
        colors = [TEAL if r is row else BLUE for r in self.filtered]
        values = [r["value"] for r in self.filtered]
        if self.scale.get() == "对数":
            if all(v > 0 for v in values):
                ax.set_xscale("log")
            else:
                limit = min((abs(v) for v in values if v), default=1.)
                ax.set_xscale("symlog", linthresh=limit)
                self.detail.configure(text=self.detail["text"]+"\n含零值，零附近采用线性刻度。")
        ax.barh(range(len(self.filtered)), values, height=.61, color=colors)
        ax.set_yticks(range(len(self.filtered)), [r["method"] for r in self.filtered], fontsize=7.2)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.set_xlabel(f"{row['metric']}  ({row['unit']})")
        ax.set_title(f"{row['scenario']}   /   {len(self.filtered)} 种方法", fontsize=9, loc="left")
        self.chart.fig.set_layout_engine("tight", pad=.8)
        self.chart.draw()

    def save(self, suffix):
        if not self.filtered:
            self.app.info("当前没有可导出的记录。", RED)
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension="." + suffix,
                                          initialdir=str(Path.home()), initialfile="AeroWorld." + suffix,
                                          filetypes=[(suffix.upper(), "*." + suffix)])
        if path:
            if Path(path).resolve().is_relative_to(Path(__file__).resolve().parents[1]):
                self.app.info("请导出至工程目录以外的位置。", RED)
                return
            if suffix == "csv":
                export_csv(path, self.filtered)
            else:
                self.chart.fig.savefig(path, dpi=320, bbox_inches="tight", format="png")
            self.app.info("已导出 " + path, TEAL)

    def test(self):
        self.scale.set("对数")
        self.compare()
        self.scale.set("线性")
        self.compare()
        if not self.rows or not self.axis.patches or len(self.table.get_children()) != len(self.filtered):
            raise RuntimeError("No metrics rendered")
