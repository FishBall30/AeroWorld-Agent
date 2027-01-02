"""Local Studio exports. Render from settled data and replace only complete files."""
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from tkinter import filedialog

from .engine_worker import ROOT
from .widgets import RED, TEAL


def _target(page, filename):
    suffix = Path(filename).suffix
    name = filedialog.asksaveasfilename(parent=page, initialdir=str(Path.home()),
                                       initialfile=filename, defaultextension=suffix,
                                       filetypes=[(suffix[1:].upper(), "*" + suffix)])
    if not name:
        return
    try:
        target = Path(name).resolve()
        if target.is_relative_to(ROOT) or target.suffix.lower() != suffix:
            raise ValueError(f"请选择工程目录以外的 {suffix} 文件。")
        return target
    except (OSError, ValueError) as exc:
        page.app.info(f"导出失败 · {exc}", RED)


def _write(target, write):
    with NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        write(tmp)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def export(page, filename, write):
    if not (target := _target(page, filename)):
        return
    try:
        _write(target, write)
    except (OSError, ValueError) as exc:
        page.app.info(f"导出失败 · {exc}", RED)
    else:
        page.app.info(f"已导出 {target}", TEAL)


def export_chart(page, chart, **data):
    """Only the UI selects a path. The cancellable worker returns PNG bytes."""
    from base64 import b64decode
    from .engine_worker import request
    if not (target := _target(page, chart + ".png")):
        return

    def generate():
        result = request("export_chart", chart=chart, data=data)
        return b64decode(result, validate=True)

    page.run("导出 PNG", generate, lambda raw: _write(target, lambda path: path.write_bytes(raw)),
             done=lambda: page.app.info(f"已导出 {target}", TEAL) if page.winfo_ismapped() else None)


def chart_bytes(chart, data):
    """Render large 320 dpi buffers in a one-shot offline process, never on Tk."""
    from io import BytesIO
    from .widgets import chart_style
    chart_style()
    target = BytesIO()
    if chart == "Diagnosis":
        from .diagnosis_plot import DiagnosisPlot
        fig = DiagnosisPlot.figure(**data)
        fig.savefig(target, dpi=320, bbox_inches="tight", format="png")
    elif chart == "Arena":
        from .experiments import Arena
        Arena.png(target, **data)
    else:
        raise ValueError("未知图表")
    return target.getvalue()


def _cell(value):
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def csv_file(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(v) for k, v in row.items()})


def diagnosis_csv(path, settings, probes, data):
    from .diagnosis_plot import HYPOTHESES
    from .experiments import entropy
    b, c, seed, alpha, live = settings
    params = dict(seed=seed, diagnosis=b, evolution=c, alpha=alpha, force_live=live,
                  calibration=data["origin"], onset=data["onset"], hits=data["hits"], due=data["due"])
    fields = [*params, "series", "step", "probe", "status", "jsd_bit", "entropy_bit", *HYPOTHESES,
              "slot", "point_mbps", "lo_mbps", "hi_mbps", "actual_mbps", "horizon_slots",
              "cumulative_coverage", "dispatch", "switch"]

    def records():
        prior = [1 / len(HYPOTHESES)] * len(HYPOTHESES)
        for row in [dict(t=0, posterior=prior, passive=prior), *probes]:
            for arm in ("posterior", "passive"):
                weights = row[arm]
                record = dict(params, series=arm, step=row["t"], entropy_bit=entropy(weights))
                if arm == "posterior" and row["t"]:
                    record.update(probe=row["probe"], status=row["status"], jsd_bit=row["jsd"])
                record.update(zip(HYPOTHESES, weights, strict=True))
                yield record
        for row in data["rows"]:
            yield dict(params, series="calibration", slot=row["t"], point_mbps=row["point"],
                       lo_mbps=row["lo"], hi_mbps=row["hi"], actual_mbps=row["actual"],
                       horizon_slots=row["safe"], cumulative_coverage=row["coverage"],
                       dispatch=row["dispatch"], switch=row["switch"])

    csv_file(path, fields, records())


def arena_csv(path, origin, modes):
    fields = ("origin", "regime", "method", "period", "slot", "URLLC_pct", "mMTC_pct", "eMBB_pct",
              "MSR_pct", "throughput_mbps", "fifo_flow_slots", "fifo_differences", "max_decision_ms")

    def records():
        for mode, (summary, history) in modes.items():
            for i, row in enumerate(summary):
                params = dict(origin=origin, regime=mode, method=row["method"])
                # The graph includes all slots, while the table covers the restricted period.
                yield dict(params, period="20-50", URLLC_pct=row["urllc"], mMTC_pct=row["mmtc"],
                           eMBB_pct=row["embb"], MSR_pct=row["msr"], fifo_flow_slots=row["checked"],
                           fifo_differences=row["differences"], max_decision_ms=row["ms"],
                           throughput_mbps=math.fsum(s["rows"][i]["throughput"] for s in history[19:])/31)
                for slot in history:
                    point = slot["rows"][i]
                    if point["method"] != row["method"]:
                        raise ValueError("策略次序与汇总不一致")
                    yield dict(params, period="slot", slot=slot["t"], MSR_pct=point["msr"],
                               throughput_mbps=point["throughput"])

    csv_file(path, fields, records())


def _block(language, text):
    # A pasted rule may itself contain Markdown fences.
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}{language}\n{text.rstrip(chr(10))}\n{fence}"


def verification_md(source, result):
    checks = {**result["checks"], "并发重放": result["burst"]}
    rows = ["# AeroWorld-Agent Studio 规则验证报告",
            f"AST、Z3 与并发重放的工作进程耗时合计 {result['verification_ms']:.3f} ms。"
            "语法检查失败时后续检查不执行。校验范围以本次证明记录与重放用例为限。",
            "## 验证结果",
            "| 检查 | 结果 |\n| --- | --- |\n" + "\n".join(
                f"| {name} | {'通过' if ok else '拦截'} |" for name, ok in checks.items()),
            "## 当前规则源码", _block("python", source),
            "## 证明记录与 MinimalCTI", _block("text", result["report"]),
            "## 修补前反例、候选差异与重放记录"]
    trace = result.get("trace", "").strip()
    rows.append(_block("diff", trace) if trace else "本次仅验证当前版本，未执行修补。")
    return "\n\n".join(rows) + "\n"


def _timeline(pen, text, width, y, panels, events, visual):
    """Draw in export pixels, independently of screen DPI and Tk geometry."""
    from .widgets import BLUE, INK, MUTED, AMBER, WHITE
    from .replay_surface import face
    colors = (BLUE, TEAL, AMBER)
    patterns = ((), (16, 8), (16, 6, 4, 6))

    def stroke(points, color, pattern=(), weight=4):
        if not pattern:
            pen.line(points, fill=color, width=weight, joint="curve")
            return
        phase, remaining = 0, pattern[0]
        for (x, y0), (x1, y1) in zip(points, points[1:]):
            length = math.hypot(x1-x, y1-y0)
            offset = 0.
            while offset < length:
                step = min(remaining, length-offset)
                if phase % 2 == 0:
                    pen.line([(x+(x1-x)*u/length, y0+(y1-y0)*u/length)
                              for u in (offset, offset+step)], fill=color, width=weight)
                offset += step
                remaining -= step
                if remaining <= 0:
                    phase = (phase+1) % len(pattern)
                    remaining = pattern[phase]

    pen.rectangle((0, y, width, y+516), fill="#F2F7FC")
    text(40, y+42, "全周期回放   /   50 个时隙", 28, INK, True)
    legend = [(f"第 {slot} 槽" + ("突变" if c == RED else "切换"), c, (8, 6))
              for slot, c in sorted(events.items())]
    legend.append((f"当前时隙 {int(visual):02d}", RED, ()))
    x = width-40
    for caption, color, dash in reversed(legend):
        text(x, y+42, caption, 23, color, True, "rm")
        x -= face(23, True).getlength(caption)+16
        stroke([(x-52, y+42), (x, y+42)], color, dash)
        x -= 94
    for index, (title, series) in enumerate(panels):
        a, b = index*width//2+26, (index+1)*width//2-26
        pen.rounded_rectangle((a, y+83, b, y+488), 14, fill=WHITE)
        text(a+24, y+126, title, 26, INK, True)
        left, right, top, bottom = a+110, b-42, y+187, y+424
        limit = 1.05*max(.01, *(float(max(v)) for _, v in series))
        low = min(0., *(float(min(v)) for _, v in series))

        def px(t):
            return left + (right-left)*(t-1)/49

        def py(v):
            return bottom - (bottom-top)*(v-low)/(limit-low)

        for i in range(5):
            v = low + (limit-low)*i/4
            pen.line((left, py(v), right, py(v)), fill="#DDE7F0", width=2)
            text(left-14, py(v), f"{v:.3g}", 20, MUTED, anchor="rm")
        ticks = set(events)
        ticks.update(t for t in (1, 10, 20, 30, 40, 50) if all(abs(t-u)>2 for u in events))
        for slot in sorted(ticks):
            text(px(slot), bottom+31, str(slot), 21, events.get(slot, MUTED), slot in events, "mm")
        for slot, color in events.items():
            stroke([(px(slot), top), (px(slot), bottom)], color, (9, 7), 3)
        x = right
        for i in reversed(range(len(series))):
            name, values = series[i]
            text(x, y+127, name, 22, colors[i], True, "rm")
            x -= face(22, True).getlength(name)+12
            stroke([(x-54, y+127), (x, y+127)], colors[i], patterns[i])
            x -= 82
            stroke([(px(t), py(v)) for t, v in enumerate(values, 1)], colors[i], patterns[i], 5)
        cursor = px(visual)
        pen.line((cursor, top-9, cursor, bottom+4), fill=RED, width=3)
        pen.polygon(((cursor-8, top-12), (cursor+8, top-12), (cursor, top)), fill=RED)


def twin_png(path, scene, config, visual, row, selected, models, revision, jammer, panels, events):
    from PIL import Image, ImageDraw
    from .replay_surface import face
    from .widgets import BLUE, INK, MUTED, NAV, PALETTE, WHITE
    scenario, seed, bandwidth, interference = config
    eta = "原场景" if bandwidth is None else f"{bandwidth:g}"
    jam = "原场景" if interference is None else "开启" if interference else "关闭"
    truth = row["truth"]
    width, height = scene.width + 788, max(820, scene.height)
    image = Image.new("RGB", (width, height+742), WHITE)
    image.paste(scene, (26, 116+(height-scene.height)//2))
    pen = ImageDraw.Draw(image)

    def text(x, y, value, size=24, color=INK, bold=False, anchor="lm"):
        pen.text((x, y), value, font=face(size, bold), fill=color, anchor=anchor)

    pen.rectangle((0, 0, width, 90), fill=NAV)
    text(36, 44, f"AeroWorld-Agent Studio    /    数字孪生    ·    {scenario}", 34, WHITE, True)
    text(width-36, 44, f"种子 {seed}    ·    η 设定 {eta}    ·    干扰 {jam}    ·    已结算 {int(visual):02d} / 50",
         26, WHITE, anchor="rm")
    right = scene.width + 62
    text(right, 141, "吞吐量与绝对误差  /  Mb/s", 28, BLUE, True)
    text(right, 197, f"真值 {truth[0]:,.2f}     ·     队列 {truth[1]:,.2f} Mbit     ·     η {row['truth_eta']:.2f}")
    cols = [right+328, right+497, right+679]
    for x, title in zip(cols, ("预测吞吐", "绝对误差", "积压 Mbit"), strict=True):
        text(x, 255, title, color=MUTED, anchor="rm")
    for i, (title, key) in enumerate(models.items()):
        y = 304 + i*54
        text(right, y, title, 25, PALETTE[i], True)
        if key not in row:
            text(cols[-1], y, "未加载该模型", color=MUTED, anchor="rm")
            continue
        forecast, backlog = row[key][:2]
        for x, value in zip(cols, (forecast, abs(forecast-truth[0]), backlog), strict=True):
            text(x, y, f"{value:,.2f}", anchor="rm")
    pen.line((right, 460, width-42, 460), fill="#DBE5EE", width=2)
    online = "在网" if row["alive"][selected] else "离线"
    text(right, 508, f"UAV {selected:02d}    /    {online}", 28, BLUE, True)
    for y, name, values in ((564, "坐标 (m)", "pos"), (614, "速度 (m/s)", "vel"),
                            (664, "C2 / Coop / Sens (Mb/s)", "peaks")):
        text(right, y, name, color=MUTED)
        text(cols[-1], y, "   ".join(f"{v:.2f}" for v in row[values][selected]), anchor="rm")
    text(right, 725, f"能量 {row['energy'][selected]:,.0f} J      ·      净空裕度 {row['clearance'][selected]:,.1f} m")
    text(right, 800, revision, 24, TEAL, True)
    text(right, 856, jammer, 24, MUTED)
    y = height+169
    for i, band in enumerate(("C2", "Coop", "Sens")):
        text(36+i*160, y, "━  " + band, 25, PALETTE[i], True)
    text(533, y, "虚线表示非视距连接，灰线表示历史航迹", color=MUTED)
    text(width-42, y, "节点位置按回放时刻插值，数值取已结算时隙。", color=MUTED, anchor="rm")
    _timeline(pen, text, width, height+226, panels, events, visual)
    image.save(path, format="PNG", dpi=(320, 320))
