"""Render ASSIGNMENT_2_REPORT.md to ASSIGNMENT_2_REPORT.pdf."""

from __future__ import annotations

from pathlib import Path

import markdown
from xhtml2pdf import pisa

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ASSIGNMENT_2_REPORT.md"
OUT = ROOT / "ASSIGNMENT_2_REPORT.pdf"

CSS = """
@page {
    size: A4;
    margin: 1.9cm 1.7cm 1.9cm 1.7cm;
    @bottom-center { content: counter(page); font-size: 9pt; color: #777777; }
}
body {
    font-family: "DejaVu Sans", Helvetica, Arial, sans-serif;
    font-size: 10.2pt;
    line-height: 1.45;
    color: #1a1a1a;
}
h1 {
    font-size: 19pt;
    color: #0b3d63;
    border-bottom: 2px solid #0b3d63;
    padding-bottom: 6px;
    margin: 0 0 12px 0;
}
h2 {
    font-size: 14.5pt;
    color: #0b3d63;
    margin: 20px 0 8px 0;
    border-bottom: 1px solid #d0d7de;
    padding-bottom: 3px;
}
h3 {
    font-size: 11.6pt;
    color: #1d4e68;
    margin: 15px 0 6px 0;
}
p { margin: 0 0 8px 0; }
ul, ol { margin: 4px 0 10px 18px; padding: 0; }
li { margin: 0 0 3px 0; }
table {
    border-collapse: collapse;
    width: 100%;
    margin: 8px 0 12px 0;
    font-size: 8.5pt;
}
th {
    background-color: #0b3d63;
    color: #ffffff;
    padding: 4px 5px;
    text-align: left;
    border: 1px solid #0b3d63;
}
td {
    border: 1px solid #cbd5e1;
    padding: 3px 5px;
    vertical-align: top;
}
tr:nth-child(even) td { background-color: #f4f7fa; }
code {
    font-family: "DejaVu Sans Mono", Consolas, monospace;
    font-size: 8.8pt;
    background-color: #f1f5f9;
    padding: 1px 4px;
}
pre {
    background-color: #f6f8fa;
    border: 1px solid #e1e4e8;
    padding: 8px;
    font-size: 8.8pt;
}
blockquote {
    border-left: 3px solid #0b3d63;
    margin: 6px 0 10px 0;
    padding: 2px 0 2px 10px;
    color: #444444;
}
hr { border: none; border-top: 1px solid #d0d7de; margin: 8px 0; }
strong { color: #0b3d63; }
"""


def main() -> int:
    text = SRC.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    # Keep the contribution statement and references on a fresh page.
    body = body.replace(
        "<h2>10. Team Member Contributions and References</h2>",
        '<h2 style="page-break-before: always;">10. Team Member Contributions and References</h2>',
    )
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )
    with open(OUT, "wb") as fh:
        result = pisa.CreatePDF(html, dest=fh, encoding="utf-8")
    if result.err:
        print(f"PDF conversion reported {result.err} error(s)")
        return 1
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
