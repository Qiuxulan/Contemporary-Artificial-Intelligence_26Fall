"""
运行 python experiments/export_report.py --set body_size=11pt
"""

import argparse
import html
import re
import struct
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
STYLE = {
    "latin_font": '"Noto Serif CJK SC"',
    "cjk_font": '"Noto Serif CJK SC"',
    "mono_font": '"DejaVu Sans Mono"',
    "body_size": "12pt",
    "line_height": "1.5",
    "h1_size": "16pt",
    "h2_size": "14pt",
    "h3_size": "12pt",
    "code_size": "10pt",
    "table_size": "9pt",
    "caption_size": "9pt",
    "page_margin": "10mm",
    "page_margin_horizontal": "13mm",
    "h3_runin": "0",
    "para_gap": "3pt",
    "para_align": "justify",
    "strip_cjk_spaces": "1",
    "h2_gap_top": "3pt",
    "h3_gap_top": "3pt",
    "fig_float_below": "0.65",
    "fig_float_force": "2,5,7,8,9",
    "fig_block_force": "1,2,3,4",
    "fig_float_width": "105mm",
    "fig_max_height": "48mm",
    "text_color": "#000000",
    "h_color": "#1f2d6b",
    "table_head_bg": "#e9ecf8",
}

CSS = Template("""
@page { size: A4; margin: ${page_margin};
  margin-left: ${page_margin_horizontal}; margin-right: ${page_margin_horizontal};
  @bottom-right { content: counter(page) " / " counter(pages); color:#64748b; font-size:8pt;
                  font-family:${latin_font}, ${cjk_font}, serif; }
}
body {font-family: ${latin_font}, ${cjk_font}, serif; font-size:${body_size};
      line-height:${line_height}; color:${text_color};}
h1, h2, h3 {font-family: ${latin_font}, ${cjk_font}, serif; font-weight:700; color:${h_color};
            line-height:${line_height}; break-after:auto;}
h1 {font-size:${h1_size}; margin:0 0 2pt; text-align:center;}
h1 + p, h1 + p + p {text-align:center;}
h2 {font-size:${h2_size}; margin:${h2_gap_top} 0 3pt; padding-bottom:1.5pt; border-bottom:.6pt solid #c8cee6;}
h3 {font-size:${h3_size}; margin:${h3_gap_top} 0 2pt;}
p.runin {margin-top:${h3_gap_top};}
span.runin-title {font-family:${latin_font}, ${cjk_font}, serif; font-weight:700; font-size:${h3_size};
                  color:${h_color}; margin-right:.6em;}
p {margin:${para_gap} 0; text-align:${para_align}; overflow-wrap:anywhere; orphans:1; widows:1;}
.english-word {hyphens:auto; hyphenate-character:"-"; overflow-wrap:normal; word-break:normal;}
strong {font-weight:700;}
code {font-family: ${mono_font}, ${cjk_font}, monospace; font-size:${code_size}; color:#1f2d6b;
      background:#f1f3fa; padding:0 1.5pt; border-radius:1.5pt;
      white-space:normal; word-break:break-all; overflow-wrap:anywhere;
      letter-spacing:0; word-spacing:0; font-variant-ligatures:none; hyphens:none;}
table {width:100%; border-collapse:collapse; font-size:${table_size}; margin:6pt 0; line-height:1.3;}
th {background:${table_head_bg}; color:${h_color}; font-weight:700; text-align:center !important;
    padding:4pt 3pt; border-bottom:1pt solid #c8cee6;}
td {padding:3pt; border-bottom:.4pt solid #dce3ed; text-align:center !important;}
tr:nth-child(even) td {background:#f7f9fc;}
figure {break-inside:avoid;}
tr {break-inside:avoid;}
thead {display:table-row-group;}
figure {margin:5pt 0 4pt; text-align:center;}
figure.figure-3 {margin-top:2pt; margin-bottom:1pt;}
figure.side {float:left; margin:2pt 4mm 2pt 0;}
figure.side.figure-5 {width:85mm !important;}
figure.block {float:none; clear:both; width:100%;}
h2, table {clear:both;}
img {display:block; margin:0 auto; width:100%; height:auto; max-height:${fig_max_height}; object-fit:contain;}
figure.side img {max-height:none;}
figure.figure-1 img {width:85%;}
figure.figure-4 img {max-height:75mm;}
figure.figure-3 img {max-height:75mm; width:98%;}
figcaption {font-size:${caption_size}; color:#333; margin:1pt 0 0; text-align:center; line-height:1.3;}
p.table-note {font-size:${caption_size}; line-height:1.3;}
""")

FIGURE_LINE = re.compile(r"^!\[(.*)\]\((.*?)\)[ \t]*$", re.M)
CJK = "\u3400-\u9fff\u3000-\u303f\uff00-\uffef"


def strip_cjk_spaces(source):
    lines = []
    in_code = False
    for line in source.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code and not line.lstrip().startswith(("|", "#", "```")):
            line = re.sub(f"(?<=[{CJK}]) +(?=[^ |])", "", line)
            line = re.sub(f"(?<=[^ |]) +(?=[{CJK}])", "", line)
            if re.search(f"[{CJK}]", line):
                line = re.sub(r"(?<=[A-Za-z0-9*)]) (?=[A-Za-z0-9(*])", "\u2009", line)
        lines.append(line)
    return "\n".join(lines)


def build_html(source, style=None, base_dir=None):
    from markdown_it import MarkdownIt

    merged = {**STYLE, **(style or {})}
    base = Path(base_dir) if base_dir else ROOT / "report"
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
    def render_text(tokens, index, options, env):
        escaped = html.escape(tokens[index].content, quote=False)
        if re.fullmatch(r"FIGPLACEHOLDER\d+END", tokens[index].content):
            return escaped
        return re.sub(r"(?<![A-Za-z])[A-Za-z]{4,}(?![A-Za-z])",
                      lambda match: '<span class="english-word" lang="en">'
                      + match.group(0) + '</span>', escaped)

    markdown.renderer.rules["text"] = render_text
    figures = []
    page_mm = 210 - 2 * float(re.sub(r"[^\d.]", "", merged["page_margin_horizontal"]))
    max_height = float(re.sub(r"[^\d.]", "", merged["fig_max_height"]))
    ratio = float(merged["fig_float_below"])

    def stash(match):
        caption, image_path = match.group(1), match.group(2)
        if not (base / image_path).is_file():
            raise FileNotFoundError(f"报告图片不存在：{base / image_path}")
        number = re.match(r"图(\d+)", caption)
        block = bool(number) and number.group(1) in merged["fig_block_force"].replace(" ", "").split(",")
        figure_class, figure_style = (" block" if block else ""), ""
        try:
            with (base / image_path).open("rb") as image_file:
                header = image_file.read(24)
            width, height = struct.unpack(">II", header[16:24])
            shown = min(page_mm, max_height * width / height)
            forced = bool(number) and number.group(1) in merged["fig_float_force"].replace(" ", "").split(",")
            if forced:
                shown = min(shown, float(re.sub(r"[^\d.]", "", merged["fig_float_width"])))
            if not block and (forced or (ratio and shown < page_mm * ratio)):
                figure_class, figure_style = " side", f' style="width:{shown:.1f}mm"'
        except (OSError, struct.error):
            pass
        if number:
            figure_class += f" figure-{number.group(1)}"
        figures.append(
            f'<figure class="fig{figure_class}"{figure_style}><img src="{html.escape(image_path, quote=True)}" alt="">'
            f'<figcaption>{markdown.renderInline(caption)}</figcaption></figure>'
        )
        return f"FIGPLACEHOLDER{len(figures) - 1}END"

    tokens = markdown.parse(FIGURE_LINE.sub(stash, source))
    if merged["strip_cjk_spaces"] == "1":
        for index, token in enumerate(tokens):
            if token.type == "inline" and index and tokens[index - 1].type == "paragraph_open":
                for child in token.children or []:
                    if child.type == "text":
                        child.content = strip_cjk_spaces(child.content)
    body = markdown.renderer.render(tokens, markdown.options, {})
    body = re.sub(f"(?<=[{CJK}])</strong> +(?=(?:<span\\b[^>]*>)?[{CJK}A-Za-z0-9])",
                  "</strong>", body)
    for index, figure in enumerate(figures):
        placeholder = f"<p>FIGPLACEHOLDER{index}END</p>"
        if placeholder not in body:
            raise ValueError(f"图片占位符未正确保留：图像{index + 1}")
        body = body.replace(placeholder, figure)
    body = body.replace("<p>注：", '<p class="table-note">注：')
    if merged["h3_runin"] == "1":
        body = re.sub(r"<h3>(.*?)</h3>\n<p>",
                      lambda match: '<p class="runin"><span class="runin-title">'
                      + match.group(1).replace(" ", "\u2002") + '</span>', body)
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<title>实验三：CIFAR-10图像分类</title><style>' + CSS.substitute(merged)
            + "</style></head><body>" + body + "</body></html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "report" / "report.md")
    parser.add_argument("--output", type=Path, default=ROOT / "report" / "report.pdf")
    parser.add_argument("--html", type=Path, help="额外保存 HTML；相对图片路径仍以输入报告目录为基准")
    parser.add_argument("--set", action="append", default=[], metavar="键=值",
                        help="覆盖样式，可重复使用；可用键：" + "、".join(STYLE))
    args = parser.parse_args()
    overrides = {}
    for item in args.set:
        key, separator, value = item.partition("=")
        if key not in STYLE or not separator or not value:
            parser.error(f"无效样式项：{item!r}")
        overrides[key] = value

    from weasyprint import HTML

    source = args.input.read_text(encoding="utf-8")
    rendered = build_html(source, overrides, args.input.parent)
    document = HTML(string=rendered, base_url=str(args.input.parent.resolve())).render()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document.write_pdf(args.output)
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        base_tag = '<base href="' + html.escape(args.input.parent.resolve().as_uri() + "/", quote=True) + '">'
        args.html.write_text(rendered.replace("<head>", "<head>" + base_tag, 1), encoding="utf-8")
    print(f"已导出 {args.output}，共 {len(document.pages)} 页。")


if __name__ == "__main__":
    main()
