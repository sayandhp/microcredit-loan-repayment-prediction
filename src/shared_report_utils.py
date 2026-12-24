"""
Shared publication-grade report builders for PDF (ReportLab), DOCX (python-docx),
and Markdown (.md) strictly supporting the 11-section Data Science Project Format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage


# Palette
NAVY_HEX = "0F172A"
BLUE_HEX = "1D4ED8"
TEAL_HEX = "0F766E"
SLATE_HEX = "475569"
LIGHT_BG_HEX = "F1F5F9"
CALLOUT_BG_HEX = "EFF6FF"
BORDER_HEX = "CBD5E1"

RL_NAVY = colors.HexColor(f"#{NAVY_HEX}")
RL_BLUE = colors.HexColor(f"#{BLUE_HEX}")
RL_TEAL = colors.HexColor(f"#{TEAL_HEX}")
RL_SLATE = colors.HexColor(f"#{SLATE_HEX}")
RL_LIGHT_BG = colors.HexColor(f"#{LIGHT_BG_HEX}")
RL_CALLOUT_BG = colors.HexColor(f"#{CALLOUT_BG_HEX}")
RL_BORDER = colors.HexColor(f"#{BORDER_HEX}")


# ---------------------------------------------------------------------------
# Helpers for structured report specification
# ---------------------------------------------------------------------------
# Each report is a dict:
# {
#   "title": str,
#   "subtitle": str,
#   "project_tag": str,
#   "client": str,
#   "date": str,
#   "kpi_strip": [(label, value), ...],
#   "sections": [
#       {
#           "number": 1,
#           "title": "Introduction",
#           "blocks": [
#               {"type": "p", "text": "..."},
#               {"type": "h3", "text": "..."},
#               {"type": "bullets", "items": ["...", "..."]},
#               {"type": "callout", "title": "...", "text": "..."},
#               {"type": "table", "caption": "...", "headers": [...], "rows": [[...], ...]},
#               {"type": "figure", "path": Path(...), "caption": "...", "width_in": 6.4},
#           ]
#       }, ...
#   ]
# }


def _escape_rl(text: str) -> str:
    """Minimal safe escaping for ReportLab XML paragraphs (keep intentional <b>/<i> tags)."""
    return text.replace("&", "&amp;")


def _strip_tags(text: str) -> str:
    """Convert minimal HTML bold/italic tags to plain/markdown text."""
    return text.replace("<b>", "**").replace("</b>", "**").replace("<i>", "*").replace("</i>", "*")


def _add_plain_runs(paragraph, text: str, base_size: float = 10.0, base_color=RGBColor(0x1E, 0x29, 0x3B)):
    """Render minimal <b>...</b> tags as bold Word runs."""
    parts = text.split("<b>")
    for idx, part in enumerate(parts):
        if idx == 0:
            if part:
                r = paragraph.add_run(part)
                r.font.size = Pt(base_size)
                r.font.color.rgb = base_color
                r.font.name = "Calibri"
        else:
            if "</b>" in part:
                bold_txt, rest = part.split("</b>", 1)
                rb = paragraph.add_run(bold_txt)
                rb.bold = True
                rb.font.size = Pt(base_size)
                rb.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
                rb.font.name = "Calibri"
                if rest:
                    rr = paragraph.add_run(rest)
                    rr.font.size = Pt(base_size)
                    rr.font.color.rgb = base_color
                    rr.font.name = "Calibri"
            else:
                r = paragraph.add_run(part)
                r.font.size = Pt(base_size)
                r.font.color.rgb = base_color
                r.font.name = "Calibri"


def _set_cell_bg(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=80, bottom=80, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color_hex=BORDER_HEX):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'  <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


# ---------------------------------------------------------------------------
# 1. Markdown Export
# ---------------------------------------------------------------------------
def _meta_pairs(spec: dict[str, Any]) -> list[tuple[str, str]]:
    pairs = []
    if spec.get("author"):
        pairs.append(("Prepared By", spec["author"]))
    if spec.get("course"):
        pairs.append(("Course", spec["course"]))
    if spec.get("instructor"):
        pairs.append(("Instructor", spec["instructor"]))
    pairs.append(("Client", spec["client"]))
    pairs.append(("Date", spec["date"]))
    return pairs


def build_markdown(spec: dict[str, Any], out_path: Path, report_dir: Path):
    meta_line = " | ".join(f"**{k}:** {v}" for k, v in _meta_pairs(spec))
    lines = [
        f"# {spec['title']}",
        f"**{spec['subtitle']}**",
        "",
        f"> **{spec['project_tag']}**",
        f"> {meta_line}",
    ]
    if spec.get("github_url"):
        lines.append(f"> **GitHub Repository:** [{spec['github_url']}]({spec['github_url']})")
    lines += [
        "",
        "## Executive KPI Summary",
        "",
        "| " + " | ".join(k for k, _ in spec["kpi_strip"]) + " |",
        "| " + " | ".join("---" for _ in spec["kpi_strip"]) + " |",
        "| " + " | ".join(f"**{v}**" for _, v in spec["kpi_strip"]) + " |",
        "",
        "## Table of Contents",
        "",
    ]
    for sec in spec["sections"]:
        anchor = f"{sec['number']}-{sec['title'].lower().replace(' ', '-').replace('(', '').replace(')', '').replace('&', '')}"
        lines.append(f"{sec['number']}. [{sec['title']}](#{anchor})")
    lines.append("")

    for sec in spec["sections"]:
        lines.append(f"## {sec['number']}. {sec['title']}")
        lines.append("")
        for blk in sec["blocks"]:
            btype = blk["type"]
            if btype == "p":
                lines.append(_strip_tags(blk["text"]))
                lines.append("")
            elif btype == "h3":
                lines.append(f"### {blk['text']}")
                lines.append("")
            elif btype == "bullets":
                for item in blk["items"]:
                    lines.append(f"- {_strip_tags(item)}")
                lines.append("")
            elif btype == "callout":
                lines.append(f"> **{_strip_tags(blk['title'])}:** {_strip_tags(blk['text'])}")
                lines.append("")
            elif btype == "table":
                if blk.get("caption"):
                    lines.append(f"**{blk['caption']}**")
                    lines.append("")
                lines.append("| " + " | ".join(str(h) for h in blk["headers"]) + " |")
                lines.append("| " + " | ".join("---" for _ in blk["headers"]) + " |")
                for row in blk["rows"]:
                    lines.append("| " + " | ".join(str(c) for c in row) + " |")
                lines.append("")
            elif btype == "figure":
                fig_path = Path(blk["path"])
                try:
                    rel = fig_path.relative_to(report_dir.parent)
                    rel_str = f"../{rel.as_posix()}"
                except ValueError:
                    rel_str = fig_path.as_posix()
                lines.append(f"![{blk['caption']}]({rel_str})")
                lines.append(f"*{blk['caption']}*")
                lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Word (.docx) Export
# ---------------------------------------------------------------------------
def build_docx(spec: dict[str, Any], out_path: Path):
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin = Inches(0.72)
        section.bottom_margin = Inches(0.68)
        section.left_margin = Inches(0.72)
        section.right_margin = Inches(0.72)
        section.different_first_page_header_footer = True

        hdr = section.header.paragraphs[0]
        hdr.text = f"{spec['project_tag']}  |  {spec['title']}"
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hdr.runs[0].font.size = Pt(8)
        hdr.runs[0].font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

        ftr = section.footer.paragraphs[0]
        who = f"{spec['author']}  •  " if spec.get("author") else ""
        ftr.text = f"{who}{spec['course'] + '  •  ' if spec.get('course') else ''}{spec['client']}  •  {spec['date']}"
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ftr.runs[0].font.size = Pt(8)
        ftr.runs[0].font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # Cover Page
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Inches(1.1)

    tag_p = doc.add_paragraph()
    r_tag = tag_p.add_run(spec["project_tag"].upper())
    r_tag.bold = True
    r_tag.font.size = Pt(11)
    r_tag.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
    r_tag.font.name = "Calibri"

    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(6)
    title_p.paragraph_format.space_after = Pt(10)
    r_t = title_p.add_run(spec["title"])
    r_t.bold = True
    r_t.font.size = Pt(28)
    r_t.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    r_t.font.name = "Calibri"

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(18)
    r_s = sub_p.add_run(spec["subtitle"])
    r_s.font.size = Pt(13)
    r_s.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    r_s.font.name = "Calibri"

    # Horizontal accent bar
    bar = doc.add_table(rows=1, cols=1)
    bar.alignment = WD_TABLE_ALIGNMENT.CENTER
    bar.rows[0].cells[0].width = Inches(7.0)
    _set_cell_bg(bar.rows[0].cells[0], BLUE_HEX)
    bar.rows[0].cells[0].text = ""
    _set_cell_margins(bar.rows[0].cells[0], top=20, bottom=20, left=0, right=0)

    # Meta info (clean two-column style card)
    meta_p = doc.add_paragraph()
    meta_p.paragraph_format.space_before = Pt(14)
    meta_p.paragraph_format.space_after = Pt(2)
    meta_p.paragraph_format.line_spacing = 1.35
    pairs = _meta_pairs(spec)
    row1 = "   |   ".join(f"<b>{k}:</b> {v}" for k, v in pairs[:3])
    row2 = "   |   ".join(f"<b>{k}:</b> {v}" for k, v in pairs[3:])
    _add_plain_runs(meta_p, row1, base_size=10)
    if row2:
        meta_p2 = doc.add_paragraph()
        meta_p2.paragraph_format.space_before = Pt(0)
        meta_p2.paragraph_format.space_after = Pt(2 if spec.get("github_url") else 18)
        _add_plain_runs(meta_p2, row2, base_size=9.5)
    if spec.get("github_url"):
        gh_p = doc.add_paragraph()
        gh_p.paragraph_format.space_before = Pt(0)
        gh_p.paragraph_format.space_after = Pt(18)
        _add_plain_runs(gh_p, f"<b>GitHub Repository:</b> {spec['github_url']}", base_size=9.5)

    # KPI Strip table
    kpi_tbl = doc.add_table(rows=2, cols=len(spec["kpi_strip"]))
    kpi_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (label, val) in enumerate(spec["kpi_strip"]):
        c_top = kpi_tbl.cell(0, idx)
        c_bot = kpi_tbl.cell(1, idx)
        _set_cell_bg(c_top, LIGHT_BG_HEX)
        _set_cell_bg(c_bot, LIGHT_BG_HEX)
        _set_cell_margins(c_top, top=120, bottom=20, left=80, right=80)
        _set_cell_margins(c_bot, top=10, bottom=120, left=80, right=80)
        p0 = c_top.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r0 = p0.add_run(label.upper())
        r0.font.size = Pt(7.5)
        r0.bold = True
        r0.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

        p1 = c_bot.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p1.add_run(val)
        r1.font.size = Pt(13)
        r1.bold = True
        r1.font.color.rgb = RGBColor(0x0F, 0x76, 0x6E)
    _set_table_borders(kpi_tbl, BORDER_HEX)

    # TOC overview on cover
    toc_h = doc.add_paragraph()
    toc_h.paragraph_format.space_before = Pt(30)
    toc_h.paragraph_format.space_after = Pt(6)
    rt = toc_h.add_run("Report Structure (11-Section Standard Format)")
    rt.bold = True
    rt.font.size = Pt(11.5)
    rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    for sec in spec["sections"]:
        tp = doc.add_paragraph()
        tp.paragraph_format.space_before = Pt(1)
        tp.paragraph_format.space_after = Pt(1.5)
        _add_plain_runs(tp, f"<b>{sec['number']}.</b>  {sec['title']}", base_size=9.5)

    doc.add_page_break()

    # Content Sections
    for sec in spec["sections"]:
        hp = doc.add_paragraph()
        hp.paragraph_format.space_before = Pt(14)
        hp.paragraph_format.space_after = Pt(6)
        hp.paragraph_format.keep_with_next = True
        pPr = hp._p.get_or_add_pPr()
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="3" w:color="{BLUE_HEX}"/></w:pBdr>')
        pPr.append(pBdr)
        rn = hp.add_run(f"{sec['number']}.  ")
        rn.bold = True
        rn.font.size = Pt(15)
        rn.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
        rt = hp.add_run(sec["title"])
        rt.bold = True
        rt.font.size = Pt(15)
        rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

        for blk in sec["blocks"]:
            btype = blk["type"]
            if btype == "p":
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(6)
                p.paragraph_format.line_spacing = 1.15
                _add_plain_runs(p, blk["text"], base_size=9.8)
            elif btype == "h3":
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(blk["text"])
                r.bold = True
                r.font.size = Pt(11)
                r.font.color.rgb = RGBColor(0x0F, 0x76, 0x6E)
            elif btype == "bullets":
                for item in blk["items"]:
                    p = doc.add_paragraph(style="List Bullet")
                    p.paragraph_format.space_before = Pt(0.5)
                    p.paragraph_format.space_after = Pt(2.5)
                    p.paragraph_format.line_spacing = 1.12
                    _add_plain_runs(p, item, base_size=9.5)
            elif btype == "callout":
                tbl = doc.add_table(rows=1, cols=1)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                c = tbl.cell(0, 0)
                _set_cell_bg(c, CALLOUT_BG_HEX)
                _set_cell_margins(c, top=100, bottom=100, left=160, right=140)
                tcPr = c._tc.get_or_add_tcPr()
                tcBorders = parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{BLUE_HEX}"/>'
                    f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
                    f'</w:tcBorders>'
                )
                tcPr.append(tcBorders)
                cp = c.paragraphs[0]
                _add_plain_runs(cp, f"<b>{blk['title']}:</b> {blk['text']}", base_size=9.4)
                sp2 = doc.add_paragraph()
                sp2.paragraph_format.space_after = Pt(3)
            elif btype == "table":
                if blk.get("caption"):
                    cap = doc.add_paragraph()
                    cap.paragraph_format.space_before = Pt(6)
                    cap.paragraph_format.space_after = Pt(2)
                    cap.paragraph_format.keep_with_next = True
                    rc = cap.add_run(blk["caption"])
                    rc.bold = True
                    rc.font.size = Pt(9.2)
                    rc.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
                headers = blk["headers"]
                rows = blk["rows"]
                tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                for j, h in enumerate(headers):
                    c = tbl.cell(0, j)
                    _set_cell_bg(c, NAVY_HEX)
                    _set_cell_margins(c, top=70, bottom=70, left=80, right=80)
                    cp = c.paragraphs[0]
                    rh = cp.add_run(str(h))
                    rh.bold = True
                    rh.font.size = Pt(8.0)
                    rh.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                for i, rdata in enumerate(rows):
                    bg = LIGHT_BG_HEX if i % 2 == 1 else "FFFFFF"
                    for j, val in enumerate(rdata):
                        c = tbl.cell(i + 1, j)
                        _set_cell_bg(c, bg)
                        _set_cell_margins(c, top=55, bottom=55, left=80, right=80)
                        cp = c.paragraphs[0]
                        rv = cp.add_run(str(val))
                        rv.font.size = Pt(7.8)
                        rv.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
                        if j == 0:
                            rv.bold = True
                _set_table_borders(tbl, BORDER_HEX)
                sp3 = doc.add_paragraph()
                sp3.paragraph_format.space_after = Pt(4)
            elif btype == "figure":
                fp = Path(blk["path"])
                if fp.exists():
                    w_in = blk.get("width_in", 6.5)
                    p_img = doc.add_paragraph()
                    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_img.paragraph_format.space_before = Pt(5)
                    p_img.paragraph_format.space_after = Pt(2)
                    p_img.paragraph_format.keep_with_next = True
                    p_img.add_run().add_picture(str(fp), width=Inches(w_in))

                    cap = doc.add_paragraph()
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    cap.paragraph_format.space_after = Pt(7)
                    rc = cap.add_run(blk["caption"])
                    rc.italic = True
                    rc.font.size = Pt(8.3)
                    rc.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    doc.save(str(out_path))


# ---------------------------------------------------------------------------
# 3. PDF Export (ReportLab)
# ---------------------------------------------------------------------------
def build_pdf(spec: dict[str, Any], out_path: Path):
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.64 * inch,
        title=spec["title"],
        author=spec.get("author", spec["client"]),
    )
    content_w = letter[0] - 1.24 * inch

    styles = getSampleStyleSheet()
    s_tag = ParagraphStyle("Tag", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10, textColor=RL_BLUE, spaceAfter=6)
    s_title = ParagraphStyle("CoverTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=RL_NAVY, spaceAfter=10)
    s_sub = ParagraphStyle("CoverSub", parent=styles["Normal"], fontName="Helvetica", fontSize=12.5, leading=17, textColor=RL_SLATE, spaceAfter=18)
    s_meta = ParagraphStyle("Meta", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, leading=13, textColor=RL_SLATE, spaceAfter=16)

    s_h1 = ParagraphStyle("SecH1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=RL_NAVY, spaceBefore=14, spaceAfter=5, keepWithNext=True)
    s_h3 = ParagraphStyle("SecH3", parent=styles["Heading3"], fontName="Helvetica-Bold", fontSize=10.2, leading=14, textColor=RL_TEAL, spaceBefore=8, spaceAfter=3, keepWithNext=True)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9.1, leading=13.2, textColor=colors.HexColor("#1E293B"), alignment=TA_JUSTIFY, spaceAfter=5.5)
    s_bullet = ParagraphStyle("Bullet", parent=s_body, leftIndent=14, bulletIndent=5, alignment=TA_LEFT, spaceAfter=2.8)
    s_cap = ParagraphStyle("Cap", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.8, leading=10.5, textColor=RL_SLATE, alignment=TA_CENTER, spaceBefore=2, spaceAfter=8)
    s_tcap = ParagraphStyle("TCap", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.6, leading=11.5, textColor=RL_NAVY, spaceBefore=6, spaceAfter=3, keepWithNext=True)
    s_callout = ParagraphStyle("Callout", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, leading=12.6, textColor=RL_NAVY)
    s_th = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.1, leading=9.2, textColor=colors.white, alignment=TA_CENTER)
    s_td = ParagraphStyle("TD", parent=styles["Normal"], fontName="Helvetica", fontSize=7.0, leading=9.0, textColor=colors.HexColor("#1E293B"), alignment=TA_CENTER)
    s_td_l = ParagraphStyle("TDL", parent=s_td, fontName="Helvetica-Bold", alignment=TA_LEFT)
    s_kpi_l = ParagraphStyle("KPIL", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=6.8, leading=9, textColor=RL_SLATE, alignment=TA_CENTER)
    s_kpi_v = ParagraphStyle("KPIV", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=RL_TEAL, alignment=TA_CENTER)

    story = []

    # Cover Page
    story.append(Spacer(1, 0.85 * inch))
    story.append(Paragraph(spec["project_tag"].upper(), s_tag))
    story.append(Paragraph(_escape_rl(spec["title"]), s_title))
    story.append(Paragraph(_escape_rl(spec["subtitle"]), s_sub))

    # Accent bar
    bar = Table([[""]], colWidths=[content_w], rowHeights=[4])
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), RL_BLUE)]))
    story.append(bar)
    story.append(Spacer(1, 0.22 * inch))

    pairs = _meta_pairs(spec)
    row1 = " &nbsp;&nbsp;|&nbsp;&nbsp; ".join(f"<b>{_escape_rl(k)}:</b> {_escape_rl(v)}" for k, v in pairs[:3])
    row2 = " &nbsp;&nbsp;|&nbsp;&nbsp; ".join(f"<b>{_escape_rl(k)}:</b> {_escape_rl(v)}" for k, v in pairs[3:])
    meta_lines = [row1]
    if row2:
        meta_lines.append(row2)
    if spec.get("github_url"):
        url = _escape_rl(spec["github_url"])
        meta_lines.append(f"<b>GitHub Repository:</b> <link href='{url}' color='#{BLUE_HEX}'>{url}</link>")
    story.append(Paragraph("<br/>".join(meta_lines), s_meta))

    # KPI Strip
    n_kpi = len(spec["kpi_strip"])
    kpi_data = [
        [Paragraph(_escape_rl(k.upper()), s_kpi_l) for k, _ in spec["kpi_strip"]],
        [Paragraph(_escape_rl(v), s_kpi_v) for _, v in spec["kpi_strip"]],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[content_w / n_kpi] * n_kpi)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), RL_LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, RL_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, RL_BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 10),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 2),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.42 * inch))

    # Cover TOC
    story.append(Paragraph("<b>Report Contents (Standard 11-Section Structure)</b>",
                           ParagraphStyle("TOCH", parent=s_h3, textColor=RL_NAVY, fontSize=10.8, spaceAfter=6)))
    toc_rows = []
    for sec in spec["sections"]:
        toc_rows.append([
            Paragraph(f"<b>{sec['number']:02d}</b>", ParagraphStyle("TN", parent=s_body, fontSize=8.8, textColor=RL_BLUE, alignment=TA_CENTER, spaceAfter=0)),
            Paragraph(_escape_rl(sec["title"]), ParagraphStyle("TT", parent=s_body, fontSize=9.2, textColor=RL_NAVY, spaceAfter=0)),
        ])
    toc_tbl = Table(toc_rows, colWidths=[0.48 * inch, content_w - 0.48 * inch])
    toc_tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(toc_tbl)
    story.append(PageBreak())

    # Sections
    for sec in spec["sections"]:
        head_tbl = Table(
            [[Paragraph(f"<font color='#{BLUE_HEX}'>{sec['number']}.</font>&nbsp;&nbsp;{_escape_rl(sec['title'])}", s_h1)]],
            colWidths=[content_w],
        )
        head_tbl.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), 1.5, RL_BLUE),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        head_tbl.keepWithNext = True
        story.append(head_tbl)
        story.append(Spacer(1, 4))

        for blk in sec["blocks"]:
            btype = blk["type"]
            if btype == "p":
                story.append(Paragraph(_escape_rl(blk["text"]), s_body))
            elif btype == "h3":
                story.append(Paragraph(_escape_rl(blk["text"]), s_h3))
            elif btype == "bullets":
                for item in blk["items"]:
                    story.append(Paragraph(f"&bull;&nbsp;&nbsp;{_escape_rl(item)}", s_bullet))
                story.append(Spacer(1, 2))
            elif btype == "callout":
                ct = Table(
                    [[Paragraph(f"<b>{_escape_rl(blk['title'])}:</b> {_escape_rl(blk['text'])}", s_callout)]],
                    colWidths=[content_w],
                )
                ct.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), RL_CALLOUT_BG),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.2, RL_BLUE),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]))
                story.append(Spacer(1, 3))
                story.append(ct)
                story.append(Spacer(1, 6))
            elif btype == "table":
                if blk.get("caption"):
                    story.append(Paragraph(_escape_rl(blk["caption"]), s_tcap))
                headers = blk["headers"]
                rows = blk["rows"]
                col_w_spec = blk.get("col_widths")
                if col_w_spec:
                    total = sum(col_w_spec)
                    col_widths = [content_w * (w / total) for w in col_w_spec]
                else:
                    # Slight extra width for first text column
                    weights = [1.8] + [1.0] * (len(headers) - 1)
                    total = sum(weights)
                    col_widths = [content_w * (w / total) for w in weights]

                tdata = [[Paragraph(_escape_rl(str(h)), s_th) for h in headers]]
                for row in rows:
                    r_cells = []
                    for j, cell in enumerate(row):
                        r_cells.append(Paragraph(_escape_rl(str(cell)), s_td_l if j == 0 else s_td))
                    tdata.append(r_cells)

                t = Table(tdata, colWidths=col_widths, repeatRows=1)
                t.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), RL_NAVY),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, RL_LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.35, RL_BORDER),
                    ("LINEBELOW", (0, -1), (-1, -1), 1.0, RL_NAVY),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(t)
                story.append(Spacer(1, 6))
            elif btype == "figure":
                fp = Path(blk["path"])
                if fp.exists():
                    with PILImage.open(fp) as im:
                        iw, ih = im.size
                    max_w = min(blk.get("width_in", 6.9) * inch, content_w)
                    aspect = ih / iw
                    img_w = max_w
                    img_h = img_w * aspect
                    max_h = blk.get("max_height_in", 4.1) * inch
                    if img_h > max_h:
                        img_h = max_h
                        img_w = img_h / aspect
                    rl_img = RLImage(str(fp), width=img_w, height=img_h)
                    cap = Paragraph(_escape_rl(blk["caption"]), s_cap)
                    story.append(KeepTogether([Spacer(1, 4), rl_img, cap]))

    def draw_header_footer(canvas, doc_obj):
        canvas.saveState()
        page_num = canvas.getPageNumber()
        if page_num > 1:
            canvas.setStrokeColor(RL_BORDER)
            canvas.setLineWidth(0.5)
            canvas.line(0.62 * inch, letter[1] - 0.5 * inch, letter[0] - 0.62 * inch, letter[1] - 0.5 * inch)
            canvas.setFont("Helvetica", 7.5)
            canvas.setFillColor(RL_SLATE)
            canvas.drawString(0.62 * inch, letter[1] - 0.44 * inch, spec["project_tag"])
            canvas.drawRightString(letter[0] - 0.62 * inch, letter[1] - 0.44 * inch, spec["title"] if len(spec["title"]) <= 68 else spec["title"][:65].rsplit(" ", 1)[0] + "…")

            canvas.line(0.62 * inch, 0.46 * inch, letter[0] - 0.62 * inch, 0.46 * inch)
            who = f"{spec['author']}  •  " if spec.get("author") else ""
            course_lbl = f"{spec['course']}  •  " if spec.get("course") else ""
            canvas.drawString(0.62 * inch, 0.33 * inch, f"{who}{course_lbl}{spec['date']}")
            canvas.drawRightString(letter[0] - 0.62 * inch, 0.33 * inch, f"Page {page_num}")
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)
