"""Editable rules with source-bound verdicts and replayable counterexamples."""
import re
import tkinter as tk

from . import engine
from .engine_worker import Session, request
from .widgets import (BG, BLUE, INK, MUTED, RED, TEAL, WHITE, Page, action,
                      field, label, line, px, rich_text, set_text)

FAULTS = {"隐私泄露": "privacy", "能量越界": "energy", "隐藏时间戳": "timestamp", "突发超售": "oversell",
          "地形净空": "terrain", "队列越界": "queue"}
FUNCTIONS = ("step_physics", "step_comm", "step_mission", "filter_observation")
TOKENS = re.compile(r"(?P<str>'[^'\n]*')|(?P<fn>\b(?:def|return|np|True|False)\b)|(?P<num>\b\d+\.?\d*)")


class Workbench(Page):
    def __init__(self, app):
        super().__init__(app)
        top = self.controls()
        self.session = Session("desktop_app.rules_worker")
        self.checked = False
        action(top, "合规基线", self.restore)
        for name, value in FAULTS.items():
            action(top, name, lambda fault=value: self.inject(fault), fg=RED)
        action(top, "自定义校验", self.check, True, "right")
        row = self.controls()
        self.target = field(row, "定位", FUNCTIONS[0], FUNCTIONS, 17)
        self.target.bind("<<ComboboxSelected>>", lambda _: self.jump())
        action(row, "反例引导修补", lambda: self.check("repair"), True)
        action(row, "恢复修补前版本", self.revert)
        tiers = engine.local_models()
        self.tier = field(row, "离线模型", tiers[0] if tiers else "未检测到", tiers or ["未检测到"], 9)
        generate = action(row, "严格解码修补", lambda: self.check("generate"))
        if not tiers:
            generate.config(state="disabled")
        self.certs = {}
        bar = line(self, BG)
        for i, name in enumerate(("C1", "C2", "C3", "C4", "Mission", "并发重放")):
            bar.columnconfigure(i, weight=1, uniform="certs")
            badge = label(bar, name, 13, INK, True)
            badge.configure(bg=WHITE, pady=px(8))
            badge.grid(row=0, column=i, sticky="ew", padx=(px(5) if i else 0, 0), pady=(0, px(8)))
            self.certs[name] = badge
        left, right = self.split(1.24)
        heading = line(left)
        label(heading, "规则源程序", 13, INK, True).pack(side="left")
        self.position = label(heading, "Ctrl + Enter  证明", 12, MUTED)
        self.position.pack(side="right")
        self.source = rich_text(left)
        self.source.configure(spacing1=0, pady=px(5))
        self.source.tag_configure("fn", foreground=BLUE)
        self.source.tag_configure("str", foreground=TEAL)
        self.source.tag_configure("num", foreground="#824CC3")
        self.source.tag_configure("fault", foreground=RED, background="#FDE4E6")
        self.source.bind("<Control-Return>", lambda _: self.check() or "break")
        self.source.bind("<KeyRelease>", self.cursor)
        self.source.bind("<ButtonRelease-1>", self.cursor)
        self.source.bind("<<Modified>>", self.edit)
        header = line(right)
        action(header, "导出验证报告", self.save, side="right")
        self.timing = label(header, "", 12, BLUE, True)
        self.timing.pack(side="left")
        label(right, "证明记录  /  MinimalCTI  /  修补差异", 13, INK, True).pack(anchor="w", pady=px(4))
        self.log = rich_text(right, read_only=True)
        self.log.tag_configure("fault", foreground=RED, background="#FFF0EF")
        self.log.tag_configure("section", foreground=BLUE, background="#E5F1FF")
        self.log.tag_configure("add", foreground=TEAL, background="#DDFAEF")
        self.backup = None
        self.verdict = None
        self.last = ""
        self.inject("", check=False)

    def enter(self):
        if not self.checked and not self.working:
            self.check()

    def close(self):
        self.app.close_session(self, self.session)

    def cursor(self, event=None):
        i, j = self.source.index("insert").split(".")
        self.position.configure(text=f"第 {i} 行，第 {int(j) + 1} 列    ·    Ctrl + Enter  证明")

    def jump(self):
        index = self.source.search("def " + self.target.get() + "(", "1.0", stopindex="end")
        if index:
            self.source.mark_set("insert", index)
            self.source.see(index)
            if self.winfo_ismapped():
                self.source.focus_set()
            self.cursor()

    def read(self):
        return self.source.get("1.0", "end-1c")

    def save(self):
        from .exports import export, verification_md
        if self.working or self.verdict is None or self.verdict[0] != self.read():
            self.app.info("请先完成当前版本的自定义校验。", RED)
            return
        text = verification_md(*self.verdict)
        export(self, "Verification.md", lambda path: path.write_text(text, encoding="utf-8"))

    def edit(self, event=None):
        self.source.edit_modified(False)
        source = self.read()
        if source == self.last:
            return
        self.last = source
        self.verdict = None
        self.timing.configure(text="等待验证")
        for tag in ("fn", "str", "num", "fault"):
            self.source.tag_remove(tag, "1.0", "end")
        if len(source) <= 65536:
            for token in TOKENS.finditer(source):
                self.source.tag_add(token.lastgroup, f"1.0 + {token.start()} chars",
                                    f"1.0 + {token.end()} chars")
        for key, badge in self.certs.items():
            badge.configure(text=f"{key}  ·  待验证", bg=WHITE, fg=MUTED)
        set_text(self.log, "源程序已更新。请重新验证当前版本。")

    def restore(self):
        self.inject("")

    def inject(self, fault, *, check=True):
        self.backup = self.read()
        set_text(self.source, engine.program(fault))
        self.edit()
        target = {"terrain": 0, "queue": 1, "oversell": 1, "privacy": 3, "timestamp": 3}.get(fault, 0)
        self.target.set(FUNCTIONS[target])
        self.jump()
        if check:
            self.check()

    def revert(self):
        if self.backup:
            previous, self.backup = self.backup, self.read()
            set_text(self.source, previous)
            self.edit()

    def check(self, mode="verify"):
        snapshot, tier = self.read(), self.tier.get()
        self.verdict = None
        self.timing.configure(text="验证中…")
        operations = {"verify": ("AST、Z3 证明与并发重放",
                                  lambda: self.session.request("verify", source=snapshot)),
                      "repair": ("反例引导修补与沙箱回放", lambda: request("repair", source=snapshot)),
                      "generate": ("本地受限解码与验证", lambda: engine.generate(snapshot, tier))}
        title, work = operations[mode]
        def checked():
            for item in work() if mode == "repair" else (work(),):
                if "source" in item and "burst" not in item:
                    candidate = item["source"]
                    review = self.session.request("verify", source=candidate)
                    trace = item.get("trace", "")
                    if candidate != snapshot and not review["passed"]:
                        # Never associate a rejected candidate's six badges with unchanged text.
                        trace += "\n候选未获通过，保留原程序。\n" + review["report"]
                        candidate = snapshot
                        review = self.session.request("verify", source=candidate)
                    item = dict(review, source=candidate, trace=trace)
                yield item

        self.run(title, checked, lambda result: self.display(snapshot, result),
                 stream=True, delay=250 if mode == "repair" else 10)

    def display(self, source, result):
        if source != self.read():
            set_text(self.log, "执行期间源程序已修改，计算结果已失效。请重新验证。")
            return
        if result.get("source", source) != source and result["passed"]:
            self.backup = source
            set_text(self.source, result["source"])
            self.edit()
        self.checked = True
        if "verification_ms" in result:
            self.verdict = (self.read(), result)
            self.timing.configure(text=f"AST + Z3 + 并发重放   {result['verification_ms']:.2f} ms")
        for name in self.certs:
            ok = result.get("burst") if name == "并发重放" else result["checks"][name]
            if ok is None:
                continue
            self.certs[name].configure(text=name + ("  ·  通过" if ok else "  ·  拦截"),
                                       bg="#D8F5ED" if ok else "#FFE5E8", fg=TEAL if ok else RED)
        self.source.tag_remove("fault", "1.0", "end")
        if result["line"]:
            i = result["line"]
            self.source.tag_add("fault", f"{i}.0", f"{i}.end")
            self.source.mark_set("insert", f"{i}.0")
            self.source.see(f"{i}.0")
            self.cursor()
        report = result["report"] + "\n\n" + result.get("trace", "")
        if "60. - global_state['aoi']" in source:
            report = "时间戳反例 · 固定时钟 60 s，掩码外输出 60 − 信息年龄，泄露采样时刻。\n" + report
        set_text(self.log, report)
        for i, text in enumerate(report.splitlines(), 1):
            if text.startswith(("Z3 ", "AST ", "@@")):
                self.log.tag_add("section", f"{i}.0", f"{i}.end")
            if text.startswith(("-", "+", "MinimalCTI")) or "拦截" in text:
                self.log.tag_add("add" if text.startswith("+") else "fault", f"{i}.0", f"{i}.end")
        if "trace" in result:
            self.log.see("end")

    def test(self):
        if not all(badge["fg"] == TEAL for badge in self.certs.values()):
            raise RuntimeError("Standard program failed")
        for fault, target in [("energy", "C1"), ("timestamp", "C4"), ("oversell", "并发重放")]:
            self.inject(fault)
            self.app.settle()
            if self.certs[target]["fg"] != RED or not self.source.tag_ranges("fault"):
                raise RuntimeError("Missing counterexample")
        self.inject("privacy")
        self.app.settle()
        if "Witness" not in self.log.get("1.0", "end") or self.certs["C4"]["fg"] != RED:
            raise RuntimeError("Privacy witness absent")
        self.check("repair")
        self.app.settle()
        if not self.log.tag_ranges("add") or not self.log.tag_ranges("fault"):
            raise RuntimeError("Repair diff absent")
        if not all(badge["fg"] == TEAL for badge in self.certs.values()):
            raise RuntimeError("Restored program failed")
