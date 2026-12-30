"""Render Milestone.md to a two-page A4 draft with ReportLab and Microsoft YaHei."""

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "output/pdf/Agentic-Milestone.pdf"
TARGET.parent.mkdir(exist_ok=True, parents=True)
pdfmetrics.registerFont(TTFont("R", "C:/Windows/Fonts/msyh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("B", "C:/Windows/Fonts/msyhbd.ttc", subfontIndex=0))
W, H = A4
M = 43
WIDTH = W - 2 * M
INK, TEXT, ACCENT, MUTED = "#102F47", "#20384A", "#006C68", "#486579"
PALE, LINE = "#EAF5F3", "#BED3D9"
cv = Canvas(str(TARGET), pagesize=A4)
cv.setTitle("基于 SAM 3 与视觉语言模型的条件目标检测")
cv.setAuthor("肖健、蒋锦豪、徐贤天")


def txt(x, y, s, size=10, font="R", color=TEXT, align="left"):
    cv.setFillColor(HexColor(color))
    cv.setFont(font, size)
    draw = {"left": cv.drawString, "center": cv.drawCentredString, "right": cv.drawRightString}
    draw[align](x, H - y, s)


def rect(x, y, w, h, fill):
    cv.setFillColor(HexColor(fill))
    cv.rect(x, H - y - h, w, h, fill=1, stroke=0)


def wrap(s, width, size, font):
    lines = []
    while s:
        i = 0
        while i < len(s) and pdfmetrics.stringWidth(s[: i + 1], font, size) <= width:
            i += 1
        if i == len(s):
            lines.append(s)
            break
        if s[i] in "、。，；？！）”" or s[i - 1] in "（“":
            i -= 1
        while (
            i > 1
            and s[i - 1].isascii()
            and s[i].isascii()
            and not s[i - 1].isspace()
            and not s[i].isspace()
        ):
            i -= 1
        lines.append(s[:i].rstrip())
        s = s[i:].lstrip()
    return lines


def paragraph(s, y, size=10.85, leading=18.4, color=TEXT):
    for line in wrap(s, WIDTH, size, "R"):
        txt(M, y + size, line, size, color=color)
        y += leading
    return y + 6


def table(lines, y, widths):
    for n, row in enumerate(lines):
        if n == 1:
            continue
        fields = [field.strip() for field in row.split("|")[1:-1]]
        sizes = [9.15, 9.15, 9.15]
        fonts = ["B", "R", "R"] if n else ["B"] * 3
        cells = [
            wrap(field, w - 14, size, font)
            for field, w, size, font in zip(fields, widths, sizes, fonts)
        ]
        height = 12 + max(map(len, cells)) * 13.5
        rect(M, y, WIDTH, height, INK if not n else "#F1F6F8" if n % 2 == 0 else "#FFFFFF")
        x = M
        for i, cell in enumerate(cells):
            for j, s in enumerate(cell):
                txt(
                    x + 7,
                    y + (height - 13.5 * len(cell)) / 2 + 10 + j * 13.5,
                    s,
                    sizes[i],
                    fonts[i],
                    "#FFFFFF" if n == 0 else ACCENT if not i else TEXT,
                )
            x += widths[i]
        y += height
    rect(M, y, WIDTH, 0.6, LINE)
    return y + 10


def diagram(y):
    txt(M, y + 11, "复核分支", 9.6, "B", ACCENT)
    txt(M + 63, y + 11, "同一份待复核列表，两次独立判断", 9.3, color=MUTED)
    labels = ["提取概念", "分割与编号", "逐框核验"]
    for i, label in enumerate(labels):
        x = M + 101 * i
        rect(x, y + 28, 84, 28, PALE)
        txt(x + 42, y + 46, label, 9.6, "B", ACCENT, "center")
        rect(x + 84, y + 41.4, 17, 1.2, ACCENT)
    rect(M + 302, y + 28, 1, 28.5, ACCENT)
    for i, label in enumerate(["完整组     原图 + 编号图 + 局部图", "对照组     原图 + 编号图"]):
        rect(M + 302, y + 27.7 + i * 28, 13, 1, ACCENT)
        rect(M + 315, y + 17 + i * 28, WIDTH - 315, 22, PALE if not i else "#F1F6F8")
        txt(M + 323, y + 31.5 + i * 28, label, 9.2, "B", ACCENT if not i else INK)
    return y + 77


def page(number, source):
    txt(M, 36, "COMPUTER VISION    /    2026 FALL", 8.6, "B", ACCENT)
    txt(W - M, 36, "课程项目阶段报告     ·     2026.12.30", 8.8, "R", MUTED, "right")
    rect(M, 46, WIDTH, 1.2, ACCENT)
    y = 58
    for block in source.strip().split("\n\n"):
        s = block.strip()
        if s.startswith("# "):
            txt(M, y + 23, s[2:], 21, "B", INK)
            y += 34
        elif s.startswith("## "):
            num, name = s[3:].split("  ")
            txt(M, y + 17, num, 12.2, "B", ACCENT)
            txt(M + 25, y + 17, name, 13, "B", INK)
            y += 30
        elif s.startswith("|"):
            if number == 1:
                widths = [102, 222, WIDTH - 324]
            elif "检查项" in s:
                widths = [89, 212, WIDTH - 301]
            else:
                widths = [80, 207, WIDTH - 287]
            y = table(s.splitlines(), y, widths)
        elif s.startswith("<!--"):
            y = diagram(y)
        elif s.startswith("> "):
            y = paragraph(s[2:], y + 3, 8.65, 13.4, MUTED)
        elif "肖健" in s and number == 1:
            txt(M, y + 11, s, 11, "B", MUTED)
            y += 23
        else:
            y = paragraph(s, y)
    print("page", number, "last y", round(y, 1))
    if y > H - 52:
        raise ValueError("Page overflow, shorten the text")
    if number == 1:
        if y > H - 82:
            raise ValueError("Page overflow above sources")
        txt(M, H - 71, "数据与方法来源", 9, "B", MUTED)
        for x, name, url in [
            (M + 83, "D³ 数据与评测工具", "https://github.com/shikras/d-cube"),
            (M + 193, "SAM 3 官方实现", "https://github.com/facebookresearch/sam3"),
            (M + 293, "Qwen-VL 模型文档", "https://help.aliyun.com/zh/model-studio/qwen3-vl-plus"),
        ]:
            txt(x, H - 71, name, 9, "R", ACCENT)
            cv.linkURL(url, (x, 68, x + pdfmetrics.stringWidth(name, "R", 9), 82), relative=0)
    rect(M, H - 48, WIDTH, 0.7, LINE)
    txt(M, H - 29, "AGENTIC VISUAL PERCEPTION    /    条件目标检测", 8.3, "B", MUTED)
    txt(W - M, H - 29, f"{number:02d}    /    02", 9.4, "B", ACCENT, "right")
    cv.showPage()


for num, source in enumerate(
    (HERE / "Milestone.md").read_text(encoding="utf8").split("\n---\n"), 1
):
    page(num, source)
cv.save()
