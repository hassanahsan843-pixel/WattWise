"""
export_pdf_and_slides.py - Generates standalone HTML presentation and report files,
and converts them into production-quality PDFs using headless Microsoft Edge.
"""

import html
import re
import subprocess
from pathlib import Path

EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

def inline(text: str) -> str:
    """Escape HTML, then apply bold and code formatting."""
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", text)


def markdown_to_html_report(md_text: str) -> str:
    """Small Markdown converter for the headings, lists, tables and images used here."""
    out, table, list_tag = [], [], None

    def close_blocks():
        nonlocal list_tag
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None
        if table:
            rows = []
            for i, cells in enumerate(table):
                tag = "th" if i == 0 else "td"
                rows.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>")
            out.append("<table>" + "".join(rows) + "</table>")
            table.clear()

    for line in md_text.split("\n"):
        s = line.strip()
        item = re.match(r"(-|\d+\.) (.*)", s)
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(set(c) <= set(":- ") for c in cells):
                table.append(cells)
            continue
        if item:
            tag = "ul" if item.group(1) == "-" else "ol"
            if list_tag != tag:
                close_blocks()
                out.append(f"<{tag}>")
                list_tag = tag
            out.append(f"<li>{inline(item.group(2))}</li>")
            continue
        close_blocks()
        heading = re.match(r"(#{1,4}) (.*)", s)
        image = re.match(r"!\[(.*?)\]\((.*?)\)", s)
        if heading:
            level = len(heading.group(1))
            out.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
        elif image:
            out.append(f"<div class='img-container'><img src='{image.group(2)}' alt='{image.group(1)}'></div>")
        elif s == "---":
            out.append("<hr>")
        elif s:
            br = "<br>" if s.startswith("**") else ""
            out.append(f"<p>{inline(s)}{br}</p>")
    close_blocks()
    html_lines = out

    body = "\n".join(html_lines)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>WattWise AI - Academic Project Report</title>
<style>
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        color: #0F172A;
        line-height: 1.6;
        padding: 40px 60px;
        max-width: 900px;
        margin: 0 auto;
    }}
    h1 {{ color: #1E3A8A; border-bottom: 2px solid #E2E8F0; padding-bottom: 8px; font-size: 26px; }}
    h2 {{ color: #1E40AF; margin-top: 28px; font-size: 20px; border-bottom: 1px solid #E2E8F0; padding-bottom: 4px; }}
    h3 {{ color: #2563EB; margin-top: 20px; font-size: 16px; }}
    h4 {{ color: #475569; font-size: 14px; margin-bottom: 4px; }}
    p, li {{ font-size: 13.5px; color: #334155; }}
    li {{ margin-bottom: 4px; }}
    code {{ background: #F1F5F9; color: #0F172A; padding: 2px 5px; border-radius: 4px; font-size: 12.5px; }}
    pre {{ background: #0F172A; color: #F8FAFC; padding: 14px; border-radius: 6px; font-size: 12px; overflow-x: auto; }}
    .table-container {{ margin: 16px 0; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ border: 1px solid #CBD5E1; padding: 8px 12px; text-align: left; }}
    th {{ background: #F1F5F9; font-weight: 600; color: #1E293B; }}
    tr:nth-child(even) {{ background: #F8FAFC; }}
    .img-container {{ text-align: center; margin: 20px 0; }}
    .img-container img {{ max-width: 100%; height: auto; border: 1px solid #E2E8F0; border-radius: 6px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }}
    .caption {{ font-size: 12px; color: #64748B; margin-top: 6px; }}
    hr {{ border: none; border-top: 1px solid #E2E8F0; margin: 24px 0; }}
    @media print {{
        body {{ padding: 10px 20px; max-width: 100%; }}
        h1, h2, h3 {{ page-break-after: avoid; }}
        table, pre, .img-container {{ page-break-inside: avoid; }}
    }}
</style>
</head>
<body>
{body}
</body>
</html>"""


def markdown_to_html_slides(md_text: str) -> str:
    slides_raw = md_text.split("\n---\n")
    slide_divs = []

    for i, s_md in enumerate(slides_raw):
        s_md = s_md.strip()
        if not s_md:
            continue
        content = markdown_to_html_report(s_md)
        # extract just body
        start = content.find("<body>") + 6
        end = content.find("</body>")
        inner = content[start:end].strip()
        slide_divs.append(f"<div class='slide' id='slide-{i+1}'>\n<div class='slide-number'>{i+1}</div>\n{inner}\n</div>")

    all_slides = "\n".join(slide_divs)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>WattWise AI - Slide Deck Presentation</title>
<style>
    body {{
        margin: 0;
        padding: 0;
        background: #0F172A;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    .slide {{
        background: #FFFFFF;
        width: 960px;
        min-height: 540px;
        margin: 30px auto;
        padding: 40px 60px;
        box-sizing: border-box;
        border-radius: 8px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.3);
        position: relative;
        display: flex;
        flex-direction: column;
        justify-content: center;
        page-break-after: always;
    }}
    .slide-number {{
        position: absolute;
        top: 20px;
        right: 30px;
        font-size: 13px;
        font-weight: 600;
        color: #94A3B8;
    }}
    h1 {{ color: #1E3A8A; font-size: 26px; margin-top: 0; }}
    h2 {{ color: #1E3A8A; font-size: 22px; margin-top: 0; border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; }}
    h3 {{ color: #2563EB; font-size: 17px; margin-top: 4px; }}
    p, li {{ font-size: 13px; color: #334155; line-height: 1.5; }}
    li {{ margin-bottom: 6px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin: 12px 0; }}
    th, td {{ border: 1px solid #CBD5E1; padding: 6px 10px; text-align: left; }}
    th {{ background: #F1F5F9; font-weight: 600; color: #1E293B; }}
    pre {{ background: #F8FAFC; color: #0F172A; border: 1px solid #E2E8F0; padding: 10px; border-radius: 4px; font-size: 11px; }}
    img {{ max-width: 80%; height: auto; border: 1px solid #E2E8F0; border-radius: 4px; display: block; margin: 0 auto; }}
    .caption {{ display: none; }}
    img {{ max-height: 350px; }}
    @page {{ size: 960px 600px; margin: 0; }}
    @media print {{
        body {{ background: #FFF; }}
        .slide {{ margin: 0; box-shadow: none; border-radius: 0; width: 960px; height: 598px; min-height: 0; overflow: hidden; padding: 24px 50px; break-after: page; }}
        .slide:last-child {{ break-after: auto; }}
    }}
</style>
</head>
<body>
{all_slides}
</body>
</html>"""


def export_all():
    rep_dir = Path("reports")
    rep_md = rep_dir / "WattWise_AI_Report.md"
    slides_md = rep_dir / "WattWise_AI_Slides.md"

    # 1. Export HTML
    report_html = rep_dir / "WattWise_AI_Report.html"
    slides_html = rep_dir / "WattWise_AI_Slides.html"

    with open(rep_md, "r", encoding="utf-8") as f:
        rep_text = f.read()
    with open(slides_md, "r", encoding="utf-8") as f:
        slides_text = f.read()

    with open(report_html, "w", encoding="utf-8") as f:
        f.write(markdown_to_html_report(rep_text))
    with open(slides_html, "w", encoding="utf-8") as f:
        f.write(markdown_to_html_slides(slides_text))

    print(f"Generated HTML Report: {report_html}")
    print(f"Generated HTML Slides: {slides_html}")

    # 2. Render to PDF via Edge Headless if available
    edge_path = Path(EDGE_EXE)
    if edge_path.exists():
        pdf_report = rep_dir / "WattWise_AI_Report.pdf"
        pdf_slides = rep_dir / "WattWise_AI_Slides.pdf"

        # Report PDF
        cmd_rep = [
            str(edge_path),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_report.resolve()}",
            str(report_html.resolve()),
        ]
        subprocess.run(cmd_rep, check=True)
        print(f"Exported PDF Report: {pdf_report}")

        # Slides PDF
        cmd_slides = [
            str(edge_path),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_slides.resolve()}",
            str(slides_html.resolve()),
        ]
        subprocess.run(cmd_slides, check=True)
        print(f"Exported PDF Slides: {pdf_slides}")
    else:
        print("Edge executable not found for PDF export, HTML generated successfully.")

if __name__ == "__main__":
    export_all()
