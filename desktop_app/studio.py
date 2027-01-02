"""Single-window navigation, illustrated tour and cancellable worker dispatch."""
from concurrent.futures import ThreadPoolExecutor
from queue import Queue, Empty, Full
from threading import Event, Thread
from time import monotonic, sleep
from pathlib import Path
import os
import tkinter as tk
from tkinter import ttk
import traceback

import matplotlib as mpl
from PIL import Image, ImageTk, ImageGrab

from .widgets import (AQUA, BG, BLUE, INK, MUTED, NAV, RED, TEAL, WHITE,
                      action, font, label, line, panel, px, theme)
from .diagnostics import log
from .engine_worker import stop_workers, task_scope
from .overview import Overview
from .twin import Sandbox
from .verification import Workbench
from .experiments import Diagnosis, Arena, Health

PAGES = (
    (Overview, "科研总览", "实验成果浏览器", "按指标比较不同场景与策略，导出当前选区。"),
    (Sandbox, "数字孪生", "三维低空网络推演", "在相同动作下并列观察真值与编译模型。"),
    (Workbench, "规则验证", "AeroRule-DSL 验证工作台", "编辑四个函数，定位反例并重新验证。"),
    (Diagnosis, "诊断与演化", "主动辨识与在线适应", "比较干预前后的后验变化，检查带宽突变后的恢复。"),
    (Arena, "切片调度", "两跳中继与多切片调度", "固定外生事件，在统一账本上比较各策略。"),
    (Health, "系统自检", "演示导览与系统健康", "逐步查看六个实验视图，核对本机运行条件。"),
)
TOUR = (
    "选择一个同单位指标，查看各方法的测量值与记录来源。",
    "连续播放到第 20 槽，比较带宽改变前后的吞吐误差与积压。",
    "注入隐私故障，运行证明并检查反例。修复后再次检查五项义务。",
    "对照主动与被动后验，随后查看漂移报警和安全视野。",
    "切换无线资源模型，比较三类业务的达标率和独立结算。",
    "检查环境、精度与求解器。速度测量受当前机器负载影响。",
)


def dispatch(fn, stream, queue, cancel):
    """Bounded producer. Never call Tk methods from this worker."""
    def emit(kind, value):
        while not cancel.is_set():
            try:
                queue.put((kind, value), timeout=.1)
                return True
            except Full:
                continue
        return False

    if cancel.is_set():
        return
    try:
        items = fn() if stream else (fn(),)
        for value in items:
            if not emit("data", value):
                return
        emit("end", None)
    except Exception as exc:
        emit("error", f"{type(exc).__name__} · {exc}")


def icon(root):
    path = Path(__file__).with_name("assets") / "aeroworld.ico"
    with Image.open(path) as original:
        image = original.convert("RGBA")
    root.app_icon = ImageTk.PhotoImage(image)
    root.iconphoto(True, root.app_icon)
    if os.name == "nt":
        root.iconbitmap(default=str(path))
    return ImageTk.PhotoImage(image.resize((px(41), px(41)), Image.Resampling.LANCZOS))


class Studio:
    def __init__(self, root, *, test=False):
        self.root, self.testing = root, test
        self.native = (not test and os.name == "nt" and bool(os.getenv("AW_STUDIO_READY"))
                       and os.environ.pop("AW_STUDIO_LAUNCHED", None) == "1")
        self.jobs, self.pools = {}, {}
        self.closing = False
        self.cleanup = []
        self.pages, self.nav = {}, []
        self.current = None
        self.errors = []
        self.guided = False
        theme(root, testing=test)
        root.report_callback_exception = self.exception
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.title("AeroWorld-Agent Studio")
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(px(1480), int(w * .96))}x{min(px(900), int(h * .90))}")
        root.minsize(min(px(1110), w), min(px(650), h - px(55)))
        if test:
            root.geometry("1600x980+0+0")
        self.logo = icon(root)
        side = tk.Frame(root, bg=NAV, width=px(183))
        side.pack(fill="y", side="left")
        side.pack_propagate(False)
        brand = line(side, pad=14)
        tk.Label(brand, image=self.logo, bg=NAV).pack(side="left")
        name = panel(brand, NAV)
        name.pack(side="left", padx=px(6))
        label(name, "AeroWorld", 17, WHITE, True).pack(anchor="w")
        label(name, "AGENT   STUDIO", 10, AQUA, True).pack(anchor="w")
        label(side, "研 究 工 作 区", 11, "#85A5C2", True).pack(anchor="w", padx=px(19), pady=px(15))
        for index, (_, name, *_) in enumerate(PAGES):
            button = tk.Button(side, text=f" {index + 1:02d}    {name}", anchor="w",
                               command=lambda i=index: self.show(i), font=font(14, True),
                               padx=px(9), pady=px(12), fg="#C5D7E6", bg=NAV, bd=0,
                               activebackground="#16456E", activeforeground=WHITE,
                               cursor="hand2", relief="flat")
            button.pack(fill="x", padx=px(9), pady=px(3))
            self.nav.append(button)
            root.bind(f"<Control-Key-{index + 1}>", lambda _, i=index: self.show(i))
        label(side, "OFFLINE    /    LOCAL", 11, AQUA, True).pack(side="bottom", pady=px(19))
        start = tk.Button(side, text="开始导览   →", bg="#16456E", fg=WHITE, bd=0,
                          font=font(13, True), activeforeground=WHITE, activebackground=BLUE,
                          cursor="hand2", pady=px(8), command=self.tour)
        start.pack(side="bottom", fill="x", padx=px(13))
        area = panel(root, BG, 16)
        area.pack(side="left", fill="both", expand=True)
        head = line(area)
        label(head, "●  本地离线", 12, TEAL, True).pack(side="right")
        self.title = label(head, "", 22, INK, True)
        self.title.pack(side="left")
        self.subtitle = label(head, "", 12, MUTED)
        self.subtitle.pack(side="left", padx=px(16))
        self.banner = panel(area, "#DDF4F1", 7)
        self.tip = label(self.banner, "", 13, TEAL, True)
        self.tip.pack(side="left", padx=px(5))
        action(self.banner, "退出", self.stop_tour, side="right")
        self.next_button = action(self.banner, "下一步  →", self.next, True, "right")
        footer = panel(area, BG)
        footer.pack(side="bottom", fill="x")
        self.stop = action(footer, "停止任务", self.cancel, side="right")
        self.stop.configure(state="disabled")
        self.busy = ttk.Progressbar(footer, length=px(85), mode="indeterminate")
        self.busy.pack(side="right", padx=px(10))
        self.status = label(footer, "就绪", 12, MUTED, anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        self.body = panel(area, BG)
        self.body.pack(fill="both", expand=True, pady=px(10))
        self.preload = None
        self.show(0)

    def schedule_preload(self, delay_ms=1500):
        """Called behind the overview's first idle draw, including on return."""
        if (not self.testing and not self.closing and self.current == 0
                and self.pages[0].loaded and 1 not in self.pages and self.preload is None):
            self.preload = self.root.after(delay_ms, self._prepare)

    def _prepare(self):
        """Only the interactive twin needs dedicated, warm model processes."""
        self.preload = None
        if not self.closing and self.current == 0 and 1 not in self.pages:
            page = self.pages[1] = Sandbox(self)
            # Do not forecast even the default scene until the page is opened.
            page.run("准备推演引擎", page.session.prepare, lambda _: None,
                     done=lambda: page.enter() if self.current == 1 else None)

    def exception(self, exc, value, trace):
        self.errors.append(str(value))
        traceback.print_exception(exc, value, trace)
        self.info(f"{exc.__name__} · {value}", RED)

    def info(self, message, color=MUTED):
        log(message)
        self.status.configure(text=" ".join(str(message).splitlines())[:150], fg=color)

    def show(self, i):
        # Only an idle overview should start the optional twin warmup.
        if i and self.preload is not None:
            self.root.after_cancel(self.preload)
            self.preload = None
        if self.current is not None and self.current != i:
            self.pages[self.current].leave()
            self.pages[self.current].pack_forget()
            for plot in self.pages[self.current].plots:
                plot.suspend()
        cls, _, title, detail = PAGES[i]
        if i not in self.pages:
            self.pages[i] = cls(self)
        self.current = i
        for k, button in enumerate(self.nav):
            button.configure(bg="#16456E" if k == i else NAV, fg=AQUA if k == i else "#C5D7E6")
        self.title.configure(text=title)
        self.subtitle.configure(text=detail)
        self.tip.configure(text=f"{i + 1}/6   {TOUR[i]}")
        self.next_button.configure(text="完成" if i == 5 else "下一步  →")
        page = self.pages[i]
        page.pack(fill="both", expand=True)
        for plot in page.plots:
            plot.resume()
        self._indicate()
        page.enter()
        return page

    def tour(self):
        self.guided = True
        self.banner.pack(before=self.body, fill="x", pady=(px(8), 0))
        self.show(0)

    def next(self):
        if self.current == 5:
            self.stop_tour()
        else:
            self.show(self.current + 1)

    def stop_tour(self):
        self.guided = False
        self.banner.pack_forget()

    @property
    def job(self):
        return self.jobs.get(self.pages.get(self.current))

    def _indicate(self):
        self.busy.stop()
        self.stop.configure(state="normal" if self.job else "disabled")
        if self.job:
            self.busy.start(12)
            self.info(self.job["name"] + " …", BLUE)
        else:
            self.status.configure(text="就绪", fg=MUTED)

    def run(self, owner, name, fn, receive, *, stream=False, delay=10, done=None):
        """One serial lane per page. A request supersedes only its own page."""
        if self.closing:
            return False
        self.cancel(owner, silent=True)
        messages, cancel = Queue(maxsize=4), Event()
        job = dict(owner=owner, name=name, receive=receive, queue=messages,
                   cancel=cancel, delay=delay, done=done, start=monotonic())
        if owner not in self.pools:
            self.pools[owner] = ThreadPoolExecutor(max_workers=1, thread_name_prefix=type(owner).__name__)

        def work():
            with task_scope(cancel):
                dispatch(fn, stream, messages, cancel)

        self.jobs[owner] = job
        job["future"] = self.pools[owner].submit(work)
        job["timer"] = self.root.after(8, self.poll, job)
        if self.job is job:
            self._indicate()
        return True

    def poll(self, job):
        if self.jobs.get(job["owner"]) is not job:
            return
        try:
            kind, value = job["queue"].get_nowait()
        except Empty:
            job["timer"] = self.root.after(12, self.poll, job)
            return
        if kind == "data":
            try:
                job["receive"](value)
            except Exception:
                self.cancel(job["owner"], silent=True)
                raise
            if self.jobs.get(job["owner"]) is job:
                job["timer"] = self.root.after(job["delay"], self.poll, job)
            return
        visible = self.job is job
        del self.jobs[job["owner"]]
        if visible:
            self._indicate()
        message = (value if kind == "error" else
                   f"{job['name']} · 已完成，耗时 {monotonic() - job['start']:.2f} s")
        if visible:
            self.info(message, RED if kind == "error" else TEAL)
        else:
            log(message)
        if kind == "error" and self.testing:
            self.errors.append(message)
        if kind != "error" and job["done"]:
            job["done"]()

    def cancel(self, owner=None, *, silent=False):
        if owner is None:
            owner = self.pages.get(self.current)
        job = self.jobs.pop(owner, None)
        if job:
            job["cancel"].set()
            job["future"].cancel()
            self.root.after_cancel(job["timer"])
            if self.pages.get(self.current) is owner:
                self._indicate()
                if not silent:
                    self.info(f"已取消 · {job['name']}")

    def close_session(self, owner, session):
        """Never close a pipe underneath its own active read or join it on Tk."""
        if not self.native:
            session.close()
            return
        pool = self.pools.get(owner)

        def finish():
            try:
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
                session.close()
            except Exception as exc:
                log(exc)

        thread = Thread(target=finish, name="Studio session cleanup", daemon=True)
        thread.start()
        self.cleanup.append(thread)

    def close(self):
        if self.closing:
            return
        self.closing = True
        if self.preload is not None:
            self.root.after_cancel(self.preload)
        for owner in list(self.jobs):
            self.cancel(owner, silent=True)
        for pool in self.pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
        try:
            stop_workers()
            self.root.withdraw()
            deadline = monotonic() + .20
            if not self.native:
                for pool in self.pools.values():
                    pool.shutdown(wait=True, cancel_futures=True)
            # Close the native drawing surface first. All Tk callbacks and
            # widget disposal stay on their owner thread, even in native mode.
            for page in sorted(self.pages.values(), key=lambda p: not isinstance(p, Sandbox)):
                try:
                    page.close()
                except Exception as exc:
                    self.errors.append(str(exc))
                    log(exc)
            if self.native:
                for thread in self.cleanup:
                    thread.join(max(0., deadline - monotonic()))
                # The launcher job reaps any worker still blocked inside a driver.
                os._exit(0)
        finally:
            self.root.destroy()

    def settle(self, timeout=120):
        deadline = monotonic() + timeout
        while self.jobs:
            self.root.update()
            if monotonic() > deadline or self.errors:
                raise RuntimeError(self.errors or "Studio event loop timeout")
            sleep(.005)
        self.root.update()

    def self_test(self):
        import numpy as np
        captured = set()
        for i, (_, name, *_) in enumerate(PAGES):
            self.nav[i].invoke()
            self.settle()
            page = self.pages[i]
            page.test()
            self.settle()
            self.root.update_idletasks()
            for plot in page.plots:
                plot.canvas.draw()
                rgb = np.asarray(plot.canvas.buffer_rgba())
                if min(rgb.shape[:2]) < 60 or rgb[:, :, 0].std() < 1.:
                    raise RuntimeError(f"Empty chart on page {i+1}")
                del rgb
            self.root.update()
            x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
            w, h = self.root.winfo_width(), self.root.winfo_height()
            if (w, h) != (1600, 980):
                raise RuntimeError(f"Unexpected client size {w}x{h}")
            # Capture only this Tk window, including when another window is above it.
            image = (ImageGrab.grab(window=self.root.winfo_id()) if os.name == "nt"
                     else ImageGrab.grab(bbox=(x, y, x+w, y+h)))
            if image.size != (w, h) or np.asarray(image.convert("L")).std() < 4.:
                raise RuntimeError("Empty window capture")
            signature = image.resize((80, 49)).tobytes()
            if signature in captured:
                raise RuntimeError("Repeated page capture")
            captured.add(signature)
            dest = os.getenv("AW_STUDIO_CAPTURE_DIR")
            if dest and not Path(dest).resolve().is_relative_to(Path(__file__).resolve().parents[1]):
                Path(dest).mkdir(exist_ok=True, parents=True)
                image.save(Path(dest) / f"view-{i+1}.png")
            image.close()
            if self.errors or not page.winfo_children() or self.job is not None:
                raise RuntimeError(self.errors or "Incomplete render")
            print(f"[{i+1}/6] {name} OK · {w}×{h}", flush=True)
        self.tour()
        for _ in PAGES:
            self.next()
        if self.guided or self.errors:
            raise RuntimeError("Tour error")


def launch(test=False):
    with mpl.rc_context():
        root = tk.Tk()
        root.withdraw()
        app = Studio(root, test=test)
        root.deiconify()
        if test:
            import psutil
            current = psutil.Process()
            try:
                root.update()
                app.self_test()
            finally:
                app.close()
            if app.errors or current.children(recursive=True):
                raise RuntimeError(app.errors or f"Residual child processes after shutdown: {current.children(recursive=True)}")
            print("Studio self-test OK", flush=True)
        else:
            root.state("zoomed")
            root.update_idletasks()
            if os.name == "nt":
                from .win_ready import announce_ready
                announce_ready(root)
            try:
                root.mainloop()
            finally:
                if not app.closing:
                    app.close()
