"""Plot the course validation grid. No model calls or test scores are used here.

Use 'python plots.py' for vector SVG (stdlib), or 'python plots.py --png' for
SVG and PNG. PNG export uses a local installation of Chrome/Chromium in
headless mode and a separate temporary browser profile. No external URLs.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import statistics
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ("GoogleLocal", "ML-20M", "YouTube", "Flickr")
ALPHAS = (0, .0625, .125, .25, .5, .75, 1, 2, 4, 8, 16)
DECAYS = (0, .01, .05, .1, .25, .5, 1, 2)
SEEDS = (0, 1, 2)
WIDTH, HEIGHT = 1920, 1080
INK, TEXT, MUTED = "#111E28", "#344F61", "#526779"
CURVE, MARK = "#105B77", "#AD4704"
GRID = "#D3DFE6"
MODES = ("仅取最近历史", "混合历史采样")


def read_stats(path):
    """Check all 2,112 rows and preserve seed pairing for every plotted cell."""
    cells = {}
    with path.open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            name, seed = row["dataset"], int(row["seed"])
            a, d = float(row["alpha"]), float(row["decay"])
            mix = {"0": 0, "1": 1, "false": 0, "true": 1}[row["mix"].lower()]
            key = (name, mix, a, d, seed)
            score = float(row["validation_mrr"])
            if key in cells or not 0 < score <= 1:
                raise ValueError(f"Duplicate or invalid record at {key}")
            cells[key] = score
    expected = set(product(DATASETS, range(2), ALPHAS, DECAYS, SEEDS))
    if set(cells) != expected:
        raise ValueError(f"Wrong table. Sample mismatches: {list(expected ^ set(cells))[:3]}")
    result = {}
    for key in product(DATASETS, range(2), ALPHAS, DECAYS):
        scores = [cells[(*key, seed)] for seed in SEEDS]
        result[key] = statistics.mean(scores), statistics.stdev(scores)
    return result


class Figure:
    """A 16:9 diagram with selectable labels and local font fallbacks."""
    def __init__(self, title, subtitle):
        self.svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(WIDTH),
                              height=str(HEIGHT), viewBox=f"0 0 {WIDTH} {HEIGHT}", role="img")
        ET.SubElement(self.svg, "title").text = title
        ET.SubElement(self.svg, "desc").text = subtitle
        self.rect(0, 0, WIDTH, HEIGHT, "#EEF3F8")
        self.rect(39, 28, 1842, 1024, "#FFFFFF", r=26)
        self.text(84, 92, title, 44, bold=True)
        self.text(84, 140, subtitle, 25, color=TEXT)
        self.line(84, 169, 1836, 169, GRID, 2)

    def node(self, tag, **attributes):
        attrs = {k.replace("_", "-"): (f"{v:.3f}" if isinstance(v, float) else str(v))
                 for k, v in attributes.items()}
        return ET.SubElement(self.svg, tag, attrs)

    def rect(self, x, y, w, h, fill, r=0, **kwargs):
        return self.node("rect", x=x, y=y, width=w, height=h, rx=r, fill=fill, **kwargs)

    def line(self, x, y, x2, y2, color=GRID, weight=1.5):
        self.node("line", x1=x, y1=y, x2=x2, y2=y2, stroke=color, stroke_width=weight)

    def text(self, x, y, content, size=20, anchor="start", color=INK, bold=False):
        font = "Arial, 'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', sans-serif"
        self.node("text", x=x, y=y, fill=color, text_anchor=anchor, font_size=size,
                  font_weight=700 if bold else 400, font_family=font,
                  style="font-variant-numeric:tabular-nums").text = str(content)

    def save(self, path):
        ET.ElementTree(self.svg).write(path, encoding="utf-8", xml_declaration=True)


def ticks_for(series):
    """Pick readable y ticks enclosing the entire mean +/- SD interval."""
    low = min(x - sd for x, sd in series)
    high = max(x + sd for x, sd in series)
    span = max(.001, high - low)
    choices = (.00025, .0005, .001, .002, .0025, .004, .005, .01, .015, .02, .025, .03,
               .04, .05, .1, .15, .2, .25, .5, 1.)
    step = next(v for v in choices if v >= span / 4.4)
    i = math.floor((low - .025 * span) / step)
    j = math.ceil((high + .025 * span) / step)
    return [n * step for n in range(i, j + 1)]


def curve_panel(fig, x, top, name, symbol, params, series):
    best, sd = max(series, key=lambda z: z[0])
    peak = next(p for p, v in zip(params, series) if v[0] == best)
    fig.text(x, top, name, 31, bold=True)
    fig.text(x + 826, top - 1, f"{symbol} = {peak:g}　　MRR {best:.5f} ± {sd:.5f}",
             23, "end", MARK, True)
    y_ticks = ticks_for(series)
    y_min, y_max = y_ticks[0], y_ticks[-1]
    left, right = x + 87, x + 795
    bottom = top + 291
    x_at = lambda i: left + (right - left) * i / (len(params) - 1)
    y_at = lambda score: bottom - 240 * (score - y_min) / (y_max - y_min)
    for tick in y_ticks:
        y = y_at(tick)
        fig.line(left - 10, y, right + 10, y)
        fig.text(left - 21, y + 7, f"{tick:.3f}", 20, "end", MUTED)
    for i, p in enumerate(params):
        x0 = x_at(i)
        fig.line(x0, bottom, x0, bottom + 6, MUTED)
        fig.text(x0, bottom + 33, f"{p:g}", 20, "middle",
                 MARK if p == peak else TEXT, p == peak)
    for i, (avg, dev) in enumerate(series):
        x0 = x_at(i)
        lo, hi = y_at(avg - dev), y_at(avg + dev)
        fig.line(x0, lo, x0, hi, "#6EA4BA", 3.5)
        for y in (lo, hi):
            fig.line(x0 - 7, y, x0 + 7, y, "#6EA4BA", 3)
    points = " ".join(f"{x_at(i):.2f},{y_at(m):.2f}" for i, (m, _) in enumerate(series))
    fig.node("polyline", fill="none", points=points, stroke=CURVE,
             stroke_width=4, stroke_linejoin="round", stroke_linecap="round")
    for i, (avg, dev) in enumerate(series):
        selected = avg == best
        mark = fig.node("circle", cx=x_at(i), cy=y_at(avg), r=9 if selected else 5.5,
                        fill=MARK if selected else "white",
                        stroke="white" if selected else CURVE, stroke_width=3)
        ET.SubElement(mark, "title").text = f"{name}   {symbol} = {params[i]:g}   {avg:.6f} ± {dev:.6f}"


def curve(stats, variable):
    alpha = variable == "alpha"
    symbol, params = ("α", ALPHAS) if alpha else ("λ", DECAYS)
    label = "结构分权重 α" if alpha else "时间衰减系数 λ"
    title = f"{label} 对验证 MRR 的影响"
    setting = "λ = 0，采用 32 负例版 GraphHead" if alpha else "α = 0，关闭 GraphHead"
    fig = Figure(title, f"仅取最近历史，{setting}。每个数据集使用固定的 16,384 条验证查询。")
    fig.line(1328, 85, 1370, 85, CURVE, 4)
    fig.node("circle", cx=1349, cy=85, r=5.5, fill="white", stroke=CURVE, stroke_width=3)
    fig.text(1381, 92, "均值", 22, color=TEXT)
    fig.line(1483, 72, 1483, 98, "#6EA4BA", 4)
    for y in (72, 98):
        fig.line(1475, y, 1491, y, "#6EA4BA", 3)
    fig.text(1500, 92, "±1 样本标准差", 22, color=TEXT)
    fig.node("circle", cx=1698, cy=85, r=8, fill=MARK)
    fig.text(1717, 92, "最高均值", 22, color=TEXT)
    for i, name in enumerate(DATASETS):
        series = [stats[name, 0, p if alpha else 0, 0 if alpha else p] for p in params]
        curve_panel(fig, 92 + (i % 2) * 907, 222 + (i // 2) * 393, name, symbol, params, series)
    fig.line(84, 980, 1836, 980, GRID, 1.5)
    fig.text(84, 1023, f"横轴为{label}，按实验取值等距排列。纵轴为验证 MRR，各子图刻度范围不同。"
             "每个点汇总种子 0、1、2。", 22, color=TEXT)
    return fig

# A common scale across both sampling methods, relative to each dataset's best
# three-seed mean. The knots are denser near zero so small gaps remain visible.
SCALE = ((0., (15, 63, 90)), (.002, (33, 100, 127)), (.01, (69, 139, 157)),
         (.03, (132, 185, 194)), (.06, (194, 221, 224)), (.10, (238, 244, 246)))


def paint(gap):
    for (low, left), (high, right) in zip(SCALE, SCALE[1:]):
        if gap <= high:
            t = min(1., max(0., (gap - low) / (high - low)))
            break
    else:
        t = 1.
    rgb = [round(a + t * (b - a)) for a, b in zip(left, right)]
    # Choose dark or white type from the relative luminance of the fill.
    lum = sum(w * ((n / 255 + .055) / 1.055) ** 2.4
              for n, w in zip(rgb, (.2126, .7152, .0722)))
    return "#%02x%02x%02x" % tuple(rgb), "#071D26" if lum >= .196 else "white"


def legend(fig):
    x, y = 1276, 89
    fig.text(x, 72, "距本数据集两种采样中的最高均值之差", 21, color=TEXT)
    gradient = ET.SubElement(fig.node("defs"), "linearGradient", id="gap")
    for i, (value, _) in enumerate(SCALE):
        ET.SubElement(gradient, "stop", offset=f"{i/(len(SCALE)-1):.4f}",
                      attrib={"stop-color": paint(value)[0]})
    fig.rect(x, y, 520, 17, "url(#gap)")
    for i, (value, _) in enumerate(SCALE):
        xx = x + i * 104
        fig.line(xx, y + 17, xx, y + 23, TEXT)
        label = f"{value:g}" if i < len(SCALE) - 1 else "≥0.10"
        fig.text(xx, y + 46, label, 18.5, "middle", TEXT)


def heat_panel(fig, stats, name, mix, x, y, detail=False):
    """Rows are lambda, columns alpha. Keep the data order of the input protocol."""
    grid = {(a, d): stats[name, mix, a, d] for a, d in product(ALPHAS, DECAYS)}
    best_global = max(stats[name, m, a, d][0] for m, a, d in product((0, 1), ALPHAS, DECAYS))
    (best_a, best_d), (best, _) = max(grid.items(), key=lambda it: it[1][0])
    w, h = (151, 35.5) if detail else (71, 35.5)
    left, first = x + 77, y + 50
    fig.text(x, y, MODES[mix] if detail else name, 29, bold=True)
    fig.text(left + w * len(ALPHAS), y, f"最高均值 {best:.5f}　α = {best_a:g}　λ = {best_d:g}",
             22.5, "end", TEXT, True)
    fig.text(left - 13, first - 12, "λ / α", 19, "end", TEXT, True)
    for col, a in enumerate(ALPHAS):
        fig.text(left + (col + .5) * w, first - 12, f"{a:g}", 19, "middle", TEXT, True)
    for row, d in enumerate(DECAYS):
        yy = first + row * h
        fig.text(left - 13, yy + h / 2 + 6, f"{d:g}", 20, "end", TEXT, True)
        for col, a in enumerate(ALPHAS):
            xx = left + col * w
            avg, sd = grid[a, d]
            peak = (avg == best)
            color, text = paint(best_global - avg)
            tile = fig.rect(xx + 1, yy + 1, w - 2, h - 2, color, r=2)
            ET.SubElement(tile, "title").text = f"{name}   α = {a:g}   λ = {d:g}   {avg:.6f} ± {sd:.6f}"
            if peak:
                fig.rect(xx + 1.8, yy + 1.8, w - 3.6, h - 3.6, "none", r=2,
                         stroke="#FFAB33", stroke_width=4)
            value = f"{avg:.5f} ± {sd:.4f}" if detail else f"{avg:.4f}"
            fig.text(xx + w / 2, yy + h / 2 + 6.5, value, 18 if detail else 19.5, "middle", text, peak)


def heatmap(stats, *, dataset=None, mix=None):
    if dataset is not None:
        title = f"{dataset} 的 α 与 λ 联合热力图"
        subtitle = "格内为验证 MRR 均值 ± 样本标准差，按三个种子统计。橙框标出每种采样下的最高均值。"
    else:
        title = "α 与 λ 联合热力图（" + MODES[mix] + "）"
        subtitle = "格内为三个种子的平均验证 MRR。橙框标出每个数据集在当前采样方式下的最高均值。"
    fig = Figure(title, subtitle)
    legend(fig)
    if dataset is not None:
        for m in (0, 1):
            heat_panel(fig, stats, dataset, m, 90, 219 + 395 * m, True)
    else:
        for i, name in enumerate(DATASETS):
            heat_panel(fig, stats, name, mix, 82 + (i % 2) * 895, 219 + (i // 2) * 395)
    fig.line(84, 974, 1836, 974, GRID)
    fig.text(84, 1019, "列为结构分权重 α，行为时间衰减系数 λ。颜色越深越接近本数据集的最高均值。"
             "逐格比较使用三个种子的均值，实际测试按各自种子选参。", 22, color=TEXT)
    return fig


def chrome_path(requested):
    if requested:
        return str(Path(requested).resolve())
    for name in ("chromium", "chromium-browser", "google-chrome", "chrome", "msedge"):
        if exe := shutil.which(name):
            return exe
    for exe in ("C:/Program Files/Google/Chrome/Application/chrome.exe",
                "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"):
        if Path(exe).is_file():
            return exe
    raise FileNotFoundError("Pass --chrome /path/to/browser, or omit --png to generate SVG only.")


def write_png(browser, svg, scale):
    """Render the generated SVG using local fonts and a temporary user profile."""
    size = WIDTH * scale, HEIGHT * scale
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        work = Path(folder)
        html = work / "figure.html"
        png = work / "figure.png"
        html.write_text(
            '<!doctype html><meta charset="utf-8">'
            '<style>html,body{margin:0;padding:0;overflow:hidden}svg{display:block;width:100vw;height:100vh}</style>'
            + svg.read_text(encoding="utf-8").split("?>", 1)[-1], encoding="utf-8")
        args = [browser, "--headless", "--no-first-run", "--no-default-browser-check", "--hide-scrollbars",
                "--disable-background-networking", "--disable-sync", "--disable-extensions",
                "--disable-component-update", "--host-resolver-rules=MAP * ~NOTFOUND",
                f"--user-data-dir={work / 'chrome'}", f"--window-size={WIDTH},{HEIGHT}",
                f"--force-device-scale-factor={scale}", f"--screenshot={png}", html.as_uri()]
        proc = subprocess.run(args, capture_output=True, timeout=90,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if proc.returncode or not png.is_file():
            raise RuntimeError(proc.stderr.decode("utf-8", errors="replace")[-800:])
        with png.open("rb") as stream:
            header = stream.read(24)
        if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != size:
            raise ValueError("Renderer returned an unexpected image size")
        shutil.copyfile(png, svg.with_suffix(".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"validation.csv")
    parser.add_argument("--out", type=Path, default=ROOT/"figures")
    parser.add_argument("--png", action="store_true", help="Also write PNG via a local Chromium browser")
    parser.add_argument("--chrome", help="Path to Chrome, Chromium or Edge")
    parser.add_argument("--scale", type=int, choices=[1, 2], default=2, help="PNG scale, defaults to 3840x2160")
    opts = parser.parse_args()
    stats = read_stats(opts.input)
    charts = {
        "alpha": curve(stats, "alpha"), "lambda": curve(stats, "lambda"),
        "heatmap_recent": heatmap(stats, mix=0), "heatmap_mix": heatmap(stats, mix=1),
        **{"heatmap_" + name: heatmap(stats, dataset=name) for name in DATASETS},
    }
    opts.out.mkdir(parents=True, exist_ok=True)
    for stem, chart in charts.items():
        chart.save(opts.out / (stem + ".svg"))
    if opts.png:
        browser = chrome_path(opts.chrome)
        for stem in charts:
            write_png(browser, opts.out / (stem + ".svg"), opts.scale)
    print(f"Validated {len(stats)} three-seed settings. Wrote {len(charts)} figures to {opts.out}")


if __name__ == "__main__":
    main()
