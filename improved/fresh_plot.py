"""Render only current-run measurements. No third-party plotting library required."""
import xml.etree.ElementTree as ET
from pathlib import Path

INK = "#18354b"
SUB = "#4c6274"
TEAL = "#04796b"
ORANGE = "#bb5114"


class Figure:
    def __init__(self, title, subtitle, width, height):
        self.root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                               viewBox=f"0 0 {width} {height}", width=str(width), height=str(height))
        ET.SubElement(self.root, "title").text = title
        self.node("rect", width=width, height=height, fill="#fff")
        self.text(30, 42, title, 26, bold=True)
        self.text(30, 76, subtitle, 16, fill=SUB)

    def node(self, tag, **attrs):
        return ET.SubElement(self.root, tag, {k.replace("_", "-"): str(v) for k,v in attrs.items()})

    def text(self, x, y, label, size=14, anchor="start", fill=INK, bold=False):
        node = self.node("text", x=x, y=y, font_size=size, text_anchor=anchor, fill=fill,
                         font_family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif",
                         font_weight=700 if bold else 400)
        node.text = str(label)

    def save(self, path):
        ET.ElementTree(self.root).write(path, encoding="utf-8", xml_declaration=True)


def panel(fig, x, y, w, h, series, color):
    """Draw a separate scale for each dataset. A single seed has no error bar."""
    vals = [v for _, v, _ in series]
    low = min(v - (sd or 0) for _,v,sd in series)
    high = max(v + (sd or 0) for _,v,sd in series)
    padding = max((high - low) * .10, .00001)
    low, high = low - padding, high + padding

    def ordinate(value):
        return y + h * (high - value) / (high - low)

    for tick in (low, (low + high) / 2, high):
        ty = ordinate(tick)
        fig.node("line", x1=x, x2=x+w, y1=ty, y2=ty, stroke="#dbe4ea")
        fig.text(x-10, ty+5, f"{tick:.5f}", 13, "end", SUB)
    points = []
    for i, (label, value, sd) in enumerate(series):
        tx = x + w * (i / (len(vals)-1) if len(vals)>1 else .5)
        if sd is not None:
            fig.node("line", x1=tx, x2=tx, y1=ordinate(value-sd), y2=ordinate(value+sd),
                     stroke=color, opacity=.45, stroke_width=4)
        if w > 800 or i % max(1, (len(vals)+5)//6) == 0 or i == len(vals)-1:
            fig.text(tx, y+h+22, f"{label:g}", 13, "middle", SUB)
        points.append((tx, ordinate(value)))
    fig.node("polyline", fill="none", stroke=color, stroke_width=2.5,
             points=" ".join(f"{x:.2f},{y:.2f}" for x,y in points))
    for tx, ty in points:
        fig.node("circle", cx=tx, cy=ty, r=3.8, fill=color)


def draw(output: Path, datasets, grid, epochs, smoke):
    """grid and epochs contain mean/SD pairs, using None where no SD exists."""
    prefix = "流程自检 · " if smoke else ""
    subtitle = "按种子取均值。多种子时竖线表示 ±1 样本标准差。各子图纵轴独立。"
    for key, label, color in (("alpha", "结构分权重 α", TEAL), ("lambda", "时间衰减 λ", ORANGE)):
        title = prefix + label + "与验证 MRR"
        other = "λ = 0" if key == "alpha" else "α = 0"
        fig = Figure(title, f"近期采样，{other}，横轴按实验档位等距排列。{subtitle}", 1024, 100+255*len(datasets))
        for j, name in enumerate(datasets):
            data = sorted((a if key=="alpha" else d, *score) for (n,a,d,m),score in grid.items()
                          if n==name and not m and (d if key=="alpha" else a)==0)
            y = 122 + j*255
            fig.text(32, y, name, 20, bold=True)
            panel(fig, 108, y+20, 850, 160, data, color)
        fig.save(output / f"{key}.svg")

    alphas = sorted({a for _,a,_,_ in grid})
    decays = sorted({d for _,_,d,_ in grid})
    for mix, stem, label in ((False, "recent", "近期采样"), (True, "mix", "混合采样")):
        fig = Figure(prefix + "联合验证 MRR · " + label,
                     "行表示 λ，列表示 α。格内按种子取均值，颜色越深越接近该数据集两种采样中的最高均值。",
                     1024, 100+360*len(datasets))
        for i, name in enumerate(datasets):
            y = 122 + 360*i
            fig.text(32, y, name, 20, bold=True)
            values = [v[0] for k,v in grid.items() if k[0]==name]
            lo, hi = min(values), max(values)
            for row, decay in enumerate(decays):
                top = y+40+34*row
                fig.text(90, top+21, f"{decay:g}", 15, "end", SUB)
                for col, alpha in enumerate(alphas):
                    left = 104+81*col
                    if row==0:
                        fig.text(left+40, top-10, f"{alpha:g}", 15, "middle", SUB)
                    value = grid[name,alpha,decay,mix][0]
                    t = (value-lo) / max(hi-lo, 1e-10)
                    rgb = (round(237-226*t), round(246-159*t), round(252-135*t))
                    fig.node("rect", x=left, y=top, width=79, height=32, fill="rgb(%d,%d,%d)" % rgb)
                    fig.text(left+40, top+21, f"{value:.5f}", 14, "middle",
                             "#ffffff" if t>.59 else INK, value==hi)
        fig.save(output / f"heatmap_{stem}.svg")

    if not epochs:
        return
    validation = any(row["val_mrr"][0] is not None for row in epochs.values())
    fig = Figure(prefix+"GraphHead 逐轮表现 · 32 个训练负例",
                 "横轴为训练轮次。"+(subtitle if validation else "公开权重仅附原始训练损失。"), 1290 if validation else 640, 95+248*len(datasets))
    for i, name in enumerate(datasets):
        y = 120+i*248
        for j, (field,label) in enumerate((("train_loss","训练损失"),("val_loss","验证损失"),("val_mrr","验证 MRR"))):
            data = sorted((ep, *row[field]) for (n,ep),row in epochs.items() if n==name and row[field][0] is not None)
            if data:
                fig.text(26+425*j, y, f"{name} · {label}", 18, bold=True)
                panel(fig, 95+425*j, y+24, 295, 157, data, TEAL if j!=1 else ORANGE)
    fig.save(output / "GraphHead.svg")
