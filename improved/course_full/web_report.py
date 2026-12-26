"""Publish report.py's Markdown tables and plots.py's SVGs as one offline HTML."""
from html import escape
from pathlib import Path
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
STYLE = """
*{box-sizing:border-box}
html{scroll-padding-top:20px}
body{margin:0;background:#eef3f8;color:#223b4b;font:16px/1.85 Arial,"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:30px auto;background:white;border-radius:22px;padding:clamp(18px,5vw,60px);overflow-wrap:anywhere}
h1,h2,h3{line-height:1.4;color:#111e28;text-wrap:balance}
h1{font-size:clamp(26px,3.5vw,43px);margin:0 0 22px}
h2{font-size:clamp(23px,2.3vw,29px);margin:0 0 .7em}
h3{font-size:clamp(19px,2vw,22px);color:#105b77;margin:1.6em 0 .5em}
nav{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:14px}
a{color:#105b77;text-decoration-thickness:1px;text-underline-offset:4px;text-decoration-color:#9dbfc9}
a:hover{color:#ad4704}
section{border-top:1px solid #d3dfe6;margin-top:2.1em;padding-top:2em}
section:first-of-type{padding:22px 28px;background:#eff7f9;border:0;border-left:4px solid #105b77}
section:first-of-type h2{font-size:21px;color:#105b77;margin-bottom:0}
section:first-of-type p:last-child{margin-bottom:0}
p,li{margin:.8em 0}
strong{color:#105b77}
ul{padding-left:1.4em}
li::marker{color:#105b77}
.scroll,figure{overflow:auto;margin:1.3em 0;max-width:100%;border-radius:10px}
figure svg{display:block;width:100%;min-width:880px;height:auto}
.scroll{border:1px solid #d3dfe6}
table{width:100%;border-collapse:separate;border-spacing:0;font-size:15px;line-height:1.5;white-space:nowrap}
th,td{padding:10px 13px;text-align:right}
thead th{background:#e6f0f5;color:#183f53}
tbody tr{background:#fff}
tbody tr:nth-child(even){background:#f6f9fb}
tbody tr:hover{background:#e3f3f4}
tbody th{background:inherit}
th:first-child{text-align:left;position:sticky;left:0;box-shadow:1px 0 #dbe6ec}
td.neg{color:#963d07}
@media(max-width:740px){
  main{margin:0;border-radius:0}
  section:first-of-type{padding:14px 16px}
  body{font-size:15px}
  table{font-size:14px}
  th,td{padding:9px}
  nav{gap:5px 14px}
}
@page{size:A4 portrait;margin:14mm}
@media print{
  body{font-size:10pt;line-height:1.6;background:white;color:black}
  main{margin:0;padding:0}
  nav{display:none}
  h1{font-size:20pt}
  h2{font-size:16pt}
  h3{font-size:13pt}
  h1,h2,h3{break-after:avoid}
  section{padding-top:1em;margin-top:1.3em}
  section:first-of-type{padding:8pt 10pt}
  p,li{orphans:2;widows:2}
  .scroll,figure{overflow:visible;break-inside:avoid;margin:.8em 0}
  figure svg{min-width:0}
  table{font-size:8.5pt}
  th,td{padding:4pt 3pt}
  th:first-child{position:static}
  tr{break-inside:avoid}
  thead th,tbody th,td{border-bottom:.4pt solid #c7d7e1}
}
"""


def inline(content):
    escaped = escape(content)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)


def table(block, label):
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in block.splitlines()]
    headers, separators, *data = rows
    if not all(re.fullmatch(r":?-{3,}:?", s) for s in separators):
        raise ValueError("Missing table header separator")
    if not data or any(len(row) != len(headers) for row in rows):
        raise ValueError(f"Incomplete table in {label}")
    parts = [f'<div class="scroll" role="region" tabindex="0" aria-label="{escape(label)}">',
             '<table><thead><tr>']
    parts.extend(f'<th scope="col">{inline(x)}</th>' for x in headers)
    parts.append('</tr></thead><tbody>')
    for first, *rest in data:
        parts.append(f'<tr><th scope="row">{inline(first)}</th>')
        for cell in rest:
            style = ' class="neg"' if re.match(r"[-−]\d", cell) else ""
            parts.append(f'<td{style}>{inline(cell)}</td>')
        parts.append('</tr>')
    parts.append('</tbody></table></div>')
    return "".join(parts)


def figure(alt, stem):
    source = (ROOT / "figures" / (stem + ".svg")).read_text(encoding="utf8")
    root = ET.fromstring(source)
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag not in {"svg", "title", "desc", "rect", "line", "text", "circle", "polyline",
                       "path", "defs", "stop", "linearGradient"}:
            raise ValueError(f"Unexpected SVG element {tag}")
        # A single HTML document scopes IDs across all embedded SVGs.
        if ident := element.get("id"):
            source = source.replace(f'id="{ident}"', f'id="{stem}-{ident}"')
            source = source.replace(f'url(#{ident})', f'url(#{stem}-{ident})')
    return (f'<figure tabindex="0" aria-label="{escape(alt)}">'
            + source[source.index("<svg "):] + '</figure>')


def render(markdown):
    title, *blocks = re.split(r"\n\s*\n", markdown.strip())
    if not title.startswith("# "):
        raise ValueError("Missing report title")
    name = escape(title[2:])
    nav, body = [], []
    listing = False
    label = name
    for block in blocks:
        if listing and not block.startswith("- "):
            body.append("</ul>")
            listing = False
        image = re.fullmatch(r"!\[(.*?)\]\(figures/([\w-]+)\.(?:png|svg)\)", block)
        if block.startswith("## "):
            label = block[3:]
            if nav:
                body.append("</section>")
            anchor = f"section-{len(nav)}"
            nav.append(f'<a href="#{anchor}">{inline(label)}</a>')
            body.append(f'<section id="{anchor}"><h2>{inline(label)}</h2>')
        elif block.startswith("### "):
            label = block[4:]
            body.append(f'<h3>{inline(label)}</h3>')
        elif block.startswith("|"):
            body.append(table(block, label))
        elif image:
            body.append(figure(*image.groups()))
        elif block.startswith("- "):
            if not listing:
                listing = True
                body.append("<ul>")
            body.extend(f"<li>{inline(line[2:])}</li>" for line in block.splitlines())
        else:
            body.append(f'<p>{inline(block)}</p>')
    if listing:
        body.append("</ul>")
    if nav:
        body.append("</section>")
    return "\n".join([
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f'<title>{name}</title><style>{STYLE}</style></head>',
        f'<body><main><h1>{name}</h1><nav aria-label="目录">',
        *nav, '</nav>', *body, '</main></body></html>', ''
    ])


if __name__ == "__main__":
    html = render((ROOT / "REPORT.md").read_text(encoding="utf8"))
    (ROOT / "REPORT.html").write_text(html, encoding="utf8", newline="\n")
    print(f'REPORT.html: {html.count("<table>")} tables, {html.count("<figure ")} figures')
