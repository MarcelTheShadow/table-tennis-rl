"""Erzeugt die Word-Projektdokumentation docs/Projektdokumentation_Table_Tennis_RL.docx.
Als Teil der Dokumentation vollständig mit KI generiert und hinsichtlich Inhalt, Fakten und Formatierung auf Korrektheit validiert.

Entspricht den formalen Vorgaben:
- Schriftart: Arial 11 pt (serifenlos), Fließtext 1,5-facher Zeilenabstand, Blocksatz
- Überschriften: linksbündig, einfacher Zeilenabstand; Ebene 1 = 16 pt fett, Ebene 2 = 14 pt fett, Ebene 3 = 12 pt fett
- Abstände: doppelter Abstand zwischen Absätzen; vor Überschriften deutlich größer als danach
- Ränder: links 3,5 cm, rechts 2,5 cm, oben 3,0 cm, unten 2,0 cm (nutzbare Breite: 15,0 cm)
- Seitenzahl: 2,0 cm vom oberen Rand, rechtsbündig, nur Zahl ohne Zusatz oder Bindestriche
- Verzeichnisse: Inhaltsverzeichnis (mit eingerückten Ebenen TOC 1–3), Abbildungsverzeichnis, Abkürzungsverzeichnis
- Nummerierung nach Kapitel: Abbildung 2-1, Tabelle 2-1, Gleichung (2-1) etc.
- Echte Word-Formeleditor-Gleichungen (OMML) mit korrektem Bruchstrich, zentriert in eigener Zeile
- KI-Hinweis inhaltlich und sprachlich identisch zur README.md
"""

import re
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

# Farbpalette: klassisch schwarz-weiß für Dokumenttext, dezente Grautöne für Tabellen
NAVY = RGBColor(0x00, 0x00, 0x00)
SLATE_BLUE = RGBColor(0x00, 0x00, 0x00)
SLATE_MID = RGBColor(0x00, 0x00, 0x00)
BODY_COLOR = RGBColor(0x00, 0x00, 0x00)
MUTED_COLOR = RGBColor(0x47, 0x55, 0x69)
ACCENT_HEX = "0F172A"
ZEBRA_HEX = "F1F5F9"
BORDER_HEX = "CBD5E1"
CALLOUT_BG_HEX = "F8FAFC"
CALLOUT_BORDER_HEX = "0EA5E9"

FONT_NAME = "Arial"
TEXT_WIDTH_CM = 15.0  # DIN A4 (21,0) - links (3,5) - rechts (2,5)
OUTPUT_PATH = Path("docs/Projektdokumentation_Table_Tennis_RL.docx")

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

# Evaluationswerte (100 feste Test-Seeds)
EVAL_T4_1065 = {
    "success": "100 / 100 (100 %)",
    "paddle_hits": "100 / 100",
    "double_hits": "0",
    "handle_hits": "0",
    "avg_reward": "12,16",
    "avg_speed": "11,86 m/s (max. 13,54 m/s)",
    "avg_spin": "102,4 rad/s (max. 152,0 rad/s)",
}
EVAL_T4_1485 = {
    "success": "100 / 100 (100 %)",
    "paddle_hits": "100 / 100",
    "double_hits": "0",
    "handle_hits": "0",
    "avg_reward": "12,14",
    "avg_speed": "11,49 m/s (max. 13,73 m/s)",
    "avg_spin": "100,4 rad/s (max. 128,1 rad/s)",
}


# ---------------------------------------------------------------------------
# XML-Hilfsfunktionen
# ---------------------------------------------------------------------------


def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for child in list(tc_pr):
        if child.tag == qn("w:shd"):
            tc_pr.remove(child)
    tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=65, bottom=65, left=90, right=90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for child in list(tc_pr):
        if child.tag == qn("w:tcMar"):
            tc_pr.remove(child)
    tc_mar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def set_table_borders(table, color: str = BORDER_HEX, sz: str = "4") -> None:
    tbl_pr = table._tbl.tblPr
    for child in list(tbl_pr):
        if child.tag == qn("w:tblBorders"):
            tbl_pr.remove(child)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def remove_all_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    for child in list(tbl_pr):
        if child.tag == qn("w:tblBorders"):
            tbl_pr.remove(child)
    tbl_pr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'  <w:top w:val="none"/><w:bottom w:val="none"/>'
            f'  <w:left w:val="none"/><w:right w:val="none"/>'
            f'  <w:insideH w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )


def set_row_cant_split(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def add_bottom_border(
    paragraph, color: str = BORDER_HEX, sz: str = "6", space: str = "3"
) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_pr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="{sz}" w:space="{space}" w:color="{color}"/>'
            f"</w:pBdr>"
        )
    )


def add_hyperlink(
    paragraph, text: str, url: str, size_pt: float = 11.0, color_hex: str = "0B57D0"
) -> None:
    """Fügt einen anklickbaren Word-Hyperlink mit Arial-Formatierung ein."""
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    r_fonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attr), FONT_NAME)
    r_pr.append(r_fonts)
    color_el = OxmlElement("w:color")
    color_el.set(qn("w:val"), color_hex)
    r_pr.append(color_el)
    u_el = OxmlElement("w:u")
    u_el.set(qn("w:val"), "single")
    r_pr.append(u_el)
    sz_val = str(int(size_pt * 2))
    sz_el = OxmlElement("w:sz")
    sz_el.set(qn("w:val"), sz_val)
    r_pr.append(sz_el)
    sz_cs = OxmlElement("w:szCs")
    sz_cs.set(qn("w:val"), sz_val)
    r_pr.append(sz_cs)
    new_run.append(r_pr)

    t_el = OxmlElement("w:t")
    t_el.text = text
    new_run.append(t_el)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_field(
    paragraph,
    field_instr: str,
    placeholder_text: str = "",
    size_pt: float = 10.0,
    color=MUTED_COLOR,
    italic: bool = False,
) -> None:
    run_begin = paragraph.add_run()
    set_run_font(run_begin, size_pt=size_pt, italic=italic, color=color)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = paragraph.add_run()
    set_run_font(run_instr, size_pt=size_pt, italic=italic, color=color)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_instr} "
    run_instr._r.append(instr)

    run_sep = paragraph.add_run()
    set_run_font(run_sep, size_pt=size_pt, italic=italic, color=color)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    if placeholder_text:
        r = paragraph.add_run(placeholder_text)
        set_run_font(r, size_pt=size_pt, italic=italic, color=color)

    run_end = paragraph.add_run()
    set_run_font(run_end, size_pt=size_pt, italic=italic, color=color)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def enable_update_fields_on_open(doc: Document) -> None:
    settings = doc.settings.element
    for child in list(settings):
        if child.tag == qn("w:updateFields"):
            settings.remove(child)
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    settings.append(upd)


def set_run_font(
    run, size_pt=11.0, bold=False, italic=False, color=BODY_COLOR, name=FONT_NAME
) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    r_pr = run._r.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attr), name)


def ensure_toc_style(
    doc: Document,
    style_id: str,
    builtin_name: str,
    left_indent_cm: float,
    bold: bool = False,
    space_after_pt: float = 3.0,
) -> None:
    """Registriert den echten integrierten Word-TOC-Stil (ohne customStyle=1, mit kleingeschriebenem Namen 'toc 1/2/3')."""
    styles_el = doc.styles.element
    for child in list(styles_el):
        if child.tag == qn("w:style") and child.get(qn("w:styleId")) == style_id:
            styles_el.remove(child)

    ind_twips = int(left_indent_cm * 567)
    tab_twips = int(TEXT_WIDTH_CM * 567)
    before_twips = int((5.0 if bold else 0.0) * 20)
    after_twips = int(space_after_pt * 20)
    bold_xml = "<w:b/><w:bCs/>" if bold else '<w:b w:val="0"/><w:bCs w:val="0"/>'

    style_xml = parse_xml(
        f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="{style_id}">'
        f'  <w:name w:val="{builtin_name}"/>'
        f'  <w:basedOn w:val="Normal"/>'
        f'  <w:next w:val="Normal"/>'
        f"  <w:autoRedefine/>"
        f'  <w:uiPriority w:val="39"/>'
        f"  <w:semiHidden/>"
        f"  <w:unhideWhenUsed/>"
        f"  <w:pPr>"
        f'    <w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{tab_twips}"/></w:tabs>'
        f'    <w:spacing w:before="{before_twips}" w:after="{after_twips}" w:line="300" w:lineRule="auto"/>'
        f'    <w:ind w:left="{ind_twips}"/>'
        f'    <w:jc w:val="left"/>'
        f"  </w:pPr>"
        f"  <w:rPr>"
        f'    <w:rFonts w:ascii="{FONT_NAME}" w:hAnsi="{FONT_NAME}" w:cs="{FONT_NAME}" w:eastAsia="{FONT_NAME}"/>'
        f"    {bold_xml}"
        f'    <w:color w:val="000000"/>'
        f'    <w:sz w:val="22"/><w:szCs w:val="22"/>'
        f"  </w:rPr>"
        f"</w:style>"
    )
    styles_el.append(style_xml)


# ---------------------------------------------------------------------------
# Echte Word-Formeleditor-Gleichungen (OMML) mit Bruchstrich
# ---------------------------------------------------------------------------


def add_omml_equation(doc: Document, omath_inner_xml: str, eq_number: str) -> None:
    """Fügt eine zentrierte OMML-Gleichung (Word-Formeleditor) in eigener Zeile mit rechtsbündiger Nummer ein."""
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    remove_all_table_borders(tbl)
    set_row_cant_split(tbl.rows[0])

    widths = [1.8, 11.4, 1.8]
    tbl_grid = tbl._tbl.tblGrid
    if tbl_grid is not None:
        for grid_col, w_cm in zip(tbl_grid.gridCol_lst, widths):
            grid_col.set(qn("w:w"), str(int(w_cm * 567)))

    for idx, w_cm in enumerate(widths):
        cell = tbl.rows[0].cells[idx]
        cell.width = Cm(w_cm)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=40, bottom=40, left=20, right=20)

    # Mittlere Zelle: OMML-Formel zentriert
    p_eq = tbl.rows[0].cells[1].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.line_spacing = 1.0
    p_eq.paragraph_format.space_before = Pt(4)
    p_eq.paragraph_format.space_after = Pt(4)
    omath_para = parse_xml(
        f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}">'
        f'  <m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>'
        f"  <m:oMath>{omath_inner_xml}</m:oMath>"
        f"</m:oMathPara>"
    )
    p_eq._p.append(omath_para)

    # Rechte Zelle: Gleichungsnummer rechtsbündig
    p_num = tbl.rows[0].cells[2].paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.line_spacing = 1.0
    p_num.paragraph_format.space_before = Pt(0)
    p_num.paragraph_format.space_after = Pt(0)
    r_num = p_num.add_run(f"({eq_number})")
    set_run_font(r_num, size_pt=10.5, color=BODY_COLOR)

    # Abstand nach Gleichung
    sp = doc.add_paragraph()
    sp.paragraph_format.line_spacing = 1.0
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(12)


# ---------------------------------------------------------------------------
# Stile & Bausteine
# ---------------------------------------------------------------------------


def configure_section_layout(
    section, pg_num_fmt: str = "decimal", pg_num_start: int = 1
) -> None:
    """Setzt DIN-A4-Seitenränder, bare PAGE-Kopfzeile (2 cm oben, rechts) und Seitennummern-Format."""
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.5)
    section.right_margin = Cm(2.5)
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(2.0)
    section.header_distance = Cm(2.0)
    section.footer_distance = Cm(1.0)

    # Eigene Kopf-/Fußzeile pro Abschnitt, damit keine Verknüpfungsartefakte entstehen
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False

    hp = section.header.paragraphs[0]
    hp.text = ""
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.line_spacing = 1.0
    hp.paragraph_format.space_before = Pt(0)
    hp.paragraph_format.space_after = Pt(0)
    add_field(hp, "PAGE", "1", size_pt=11.0, color=BODY_COLOR, italic=False)

    fp = section.footer.paragraphs[0]
    fp.text = ""

    # OOXML <w:pgNumType w:fmt="..." w:start="..."/>
    sect_pr = section._sectPr
    for child in list(sect_pr):
        if child.tag == qn("w:pgNumType"):
            sect_pr.remove(child)
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:fmt"), pg_num_fmt)
    pg_num.set(qn("w:start"), str(pg_num_start))
    sect_pr.append(pg_num)


def configure_styles(doc: Document) -> None:
    # Abschnitt 1 (Verzeichnisse): große römische Ziffern (I, II, ...)
    configure_section_layout(doc.sections[0], pg_num_fmt="upperRoman", pg_num_start=1)

    # Normal: Arial 11 pt, 1,5-facher Zeilenabstand, Blocksatz, doppelter Absatzabstand
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(11.0)
    normal.font.color.rgb = BODY_COLOR
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(16.5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Ebene 1: 16 pt fett, linksbündig, einfacher Zeilenabstand, Abstand davor > danach
    h1 = doc.styles["Heading 1"]
    h1.font.name = FONT_NAME
    h1.font.size = Pt(16.0)
    h1.font.bold = True
    h1.font.color.rgb = NAVY
    h1.paragraph_format.line_spacing = 1.0
    h1.paragraph_format.space_before = Pt(28)
    h1.paragraph_format.space_after = Pt(9)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # Ebene 2: 14 pt fett, linksbündig, einfacher Zeilenabstand, Abstand davor > danach
    h2 = doc.styles["Heading 2"]
    h2.font.name = FONT_NAME
    h2.font.size = Pt(14.0)
    h2.font.bold = True
    h2.font.color.rgb = SLATE_BLUE
    h2.paragraph_format.line_spacing = 1.0
    h2.paragraph_format.space_before = Pt(22)
    h2.paragraph_format.space_after = Pt(7)
    h2.paragraph_format.keep_with_next = True
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # Ebene 3: 12 pt fett, linksbündig, einfacher Zeilenabstand, Abstand davor > danach
    h3 = doc.styles["Heading 3"]
    h3.font.name = FONT_NAME
    h3.font.size = Pt(12.0)
    h3.font.bold = True
    h3.font.color.rgb = SLATE_MID
    h3.paragraph_format.line_spacing = 1.0
    h3.paragraph_format.space_before = Pt(18)
    h3.paragraph_format.space_after = Pt(5)
    h3.paragraph_format.keep_with_next = True
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # Inhaltsverzeichnis-Ebenen entsprechend einrücken (echte integrierte Word-Stile toc 1/2/3)
    ensure_toc_style(
        doc, "TOC1", "toc 1", left_indent_cm=0.0, bold=True, space_after_pt=4.0
    )
    ensure_toc_style(
        doc, "TOC2", "toc 2", left_indent_cm=0.6, bold=False, space_after_pt=2.5
    )
    ensure_toc_style(
        doc, "TOC3", "toc 3", left_indent_cm=1.2, bold=False, space_after_pt=2.0
    )


def add_h1(doc: Document, text: str, page_break_before: bool = False):
    p = doc.add_heading(text, level=1)
    if page_break_before:
        p.paragraph_format.page_break_before = True
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for r in p.runs:
        set_run_font(r, size_pt=16.0, bold=True, color=NAVY)
    return p


def add_h2(doc: Document, text: str):
    p = doc.add_heading(text, level=2)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for r in p.runs:
        set_run_font(r, size_pt=14.0, bold=True, color=SLATE_BLUE)
    return p


def add_h3(doc: Document, text: str):
    p = doc.add_heading(text, level=3)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for r in p.runs:
        set_run_font(r, size_pt=12.0, bold=True, color=SLATE_MID)
    return p


def add_body(doc: Document, text: str, space_after: float = 16.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    for token in re.split(r"(_\{[^}]+\}|\^\{[^}]+\})", text):
        if not token:
            continue
        if token.startswith("_{") and token.endswith("}"):
            r = p.add_run(token[2:-1])
            set_run_font(r, size_pt=11.0)
            r.font.subscript = True
        elif token.startswith("^{") and token.endswith("}"):
            r = p.add_run(token[2:-1])
            set_run_font(r, size_pt=11.0)
            r.font.superscript = True
        else:
            r = p.add_run(token)
            set_run_font(r, size_pt=11.0)
    return p


def add_rich_bullet(doc: Document, lead: str, text: str, space_after: float = 8.0):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    if lead:
        r_lead = p.add_run(lead)
        set_run_font(r_lead, size_pt=11.0, bold=True, color=NAVY)
    r_text = p.add_run(text)
    set_run_font(r_text, size_pt=11.0)
    return p


def add_callout(
    doc: Document, title: str, text: str, border_hex: str = CALLOUT_BORDER_HEX
):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Cm(TEXT_WIDTH_CM)
    set_cell_shading(cell, CALLOUT_BG_HEX)
    set_cell_margins(cell, top=90, bottom=90, left=140, right=130)
    cell._tc.get_or_add_tcPr().append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:left w:val="single" w:sz="18" w:space="0" w:color="{border_hex}"/>'
            f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f"</w:tcBorders>"
        )
    )
    set_row_cant_split(tbl.rows[0])

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    rt = p.add_run(f"{title} ")
    set_run_font(rt, size_pt=10.5, bold=True, color=NAVY)
    rb = p.add_run(text)
    set_run_font(rb, size_pt=10.5, color=BODY_COLOR)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.line_spacing = 1.0
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(14)


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    font_size: float = 9.0,
    caption: str | None = None,
    keep_together: bool = False,
    cell_pad_v: int = 55,
):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for idx, (text, width_cm) in enumerate(zip(headers, col_widths_cm)):
        cell = hdr_row.cells[idx]
        cell.width = Cm(width_cm)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, ACCENT_HEX)
        set_cell_margins(
            cell, top=cell_pad_v + 15, bottom=cell_pad_v + 15, left=80, right=80
        )
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        if keep_together:
            p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        set_run_font(r, size_pt=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, row_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        set_row_cant_split(row)
        bg = ZEBRA_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, (text, width_cm) in enumerate(zip(row_data, col_widths_cm)):
            cell = row.cells[c_idx]
            cell.width = Cm(width_cm)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=cell_pad_v, bottom=cell_pad_v, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if keep_together and r_idx < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(text)
            set_run_font(
                r,
                size_pt=font_size,
                bold=(c_idx == 0),
                color=(NAVY if c_idx == 0 else BODY_COLOR),
            )

    tbl_grid = tbl._tbl.tblGrid
    if tbl_grid is not None:
        for grid_col, width_cm in zip(tbl_grid.gridCol_lst, col_widths_cm):
            grid_col.set(qn("w:w"), str(int(width_cm * 567)))

    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.line_spacing = 1.0
        cp.paragraph_format.space_before = Pt(3)
        cp.paragraph_format.space_after = Pt(16)
        if caption.startswith("Tabelle ") and ":" in caption:
            head, rest = caption.split(":", 1)
            label_num = head.replace("Tabelle ", "").strip()
            chap, seq_num = label_num.split("-", 1)
            r_pre = cp.add_run(f"Tabelle {chap}-")
            set_run_font(r_pre, size_pt=9.0, italic=True, color=BODY_COLOR)
            add_field(
                cp,
                "SEQ Tabelle \\* ARABIC \\s 1 \\* MERGEFORMAT",
                seq_num,
                size_pt=9.0,
                color=BODY_COLOR,
                italic=True,
            )
            r_post = cp.add_run(f":{rest}")
            set_run_font(r_post, size_pt=9.0, italic=True, color=BODY_COLOR)
        else:
            r = cp.add_run(caption)
            set_run_font(r, size_pt=9.0, italic=True, color=BODY_COLOR)
    else:
        sp = doc.add_paragraph()
        sp.paragraph_format.line_spacing = 1.0
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(12)

    return tbl


def add_figure(
    doc: Document,
    image_path: str,
    width_cm: float,
    label_num: str,
    description: str,
    source_label: str | None = None,
    source_url: str | None = None,
) -> None:
    """Fügt eine zentrierte Abbildung mit kapitelbasierter Nummerierung (z. B. 2-1), SEQ-Feld und optionalem Quellenlink ein."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(image_path, width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.line_spacing = 1.0
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(16)

    chap, seq_num = label_num.split("-", 1)
    r_pre = p_cap.add_run(f"Abbildung {chap}-")
    set_run_font(r_pre, size_pt=9.5, italic=True, color=BODY_COLOR)
    add_field(
        p_cap,
        "SEQ Abbildung \\* ARABIC \\s 1 \\* MERGEFORMAT",
        seq_num,
        size_pt=9.5,
        color=BODY_COLOR,
        italic=True,
    )
    if source_label and source_url:
        r_post = p_cap.add_run(f": {description} (Quelle: ")
        set_run_font(r_post, size_pt=9.5, italic=True, color=BODY_COLOR)
        add_hyperlink(p_cap, source_label, source_url, size_pt=9.5)
        r_end = p_cap.add_run(").")
        set_run_font(r_end, size_pt=9.5, italic=True, color=BODY_COLOR)
    else:
        r_post = p_cap.add_run(f": {description}")
        set_run_font(r_post, size_pt=9.5, italic=True, color=BODY_COLOR)


def add_dir_heading(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    set_run_font(r, size_pt=16.0, bold=True, color=NAVY)


def add_toc_page(doc: Document) -> None:
    add_dir_heading(doc, "Inhalt")

    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.line_spacing = 1.3
    p_toc.paragraph_format.space_before = Pt(4)
    p_toc.paragraph_format.space_after = Pt(14)
    p_toc.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_field(
        p_toc,
        'TOC \\o "1-3" \\h \\z \\u',
        "Bitte öffnen Sie das Dokument in Microsoft Word oder LibreOffice Writer und aktualisieren Sie dieses Feld (Rechtsklick → „Felder aktualisieren“), um das Inhaltsverzeichnis inklusive Seitenzahlen zu füllen.",
        size_pt=10.5,
        color=MUTED_COLOR,
    )


def add_end_directories(doc: Document) -> None:
    """Fügt Abbildungs-, Tabellen- und Abkürzungsverzeichnis als Heading 1 am Dokumentende ein."""
    add_h1(doc, "Abbildungsverzeichnis", page_break_before=True)
    p_lof = doc.add_paragraph()
    p_lof.paragraph_format.line_spacing = 1.3
    p_lof.paragraph_format.space_before = Pt(2)
    p_lof.paragraph_format.space_after = Pt(16)
    p_lof.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_field(
        p_lof,
        'TOC \\h \\z \\c "Abbildung"',
        "Bitte aktualisieren Sie dieses Feld in Microsoft Word oder LibreOffice Writer (Rechtsklick → „Felder aktualisieren“), um das Abbildungsverzeichnis inklusive Seitenzahlen zu füllen.",
        size_pt=10.5,
        color=MUTED_COLOR,
    )

    add_h1(doc, "Tabellenverzeichnis")
    p_lot = doc.add_paragraph()
    p_lot.paragraph_format.line_spacing = 1.3
    p_lot.paragraph_format.space_before = Pt(2)
    p_lot.paragraph_format.space_after = Pt(16)
    p_lot.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_field(
        p_lot,
        'TOC \\h \\z \\c "Tabelle"',
        "Bitte aktualisieren Sie dieses Feld in Microsoft Word oder LibreOffice Writer (Rechtsklick → „Felder aktualisieren“), um das Tabellenverzeichnis inklusive Seitenzahlen zu füllen.",
        size_pt=10.5,
        color=MUTED_COLOR,
    )

    add_h1(doc, "Abkürzungsverzeichnis", page_break_before=True)
    add_styled_table(
        doc,
        ["Abkürzung", "Bedeutung"],
        [
            ["3D", "Dreidimensional"],
            ["CPU", "Central Processing Unit (Hauptprozessor)"],
            ["DoF", "Degrees of Freedom (Freiheitsgrade)"],
            ["FPS", "Frames per Second (Bilder pro Sekunde)"],
            ["ITTF", "International Table Tennis Federation (Tischtennis-Weltverband)"],
            ["KI", "Künstliche Intelligenz"],
            ["LLM", "Large Language Model (großes Sprachmodell)"],
            ["Mio.", "Millionen"],
            [
                "MLP",
                "Multi-Layer Perceptron (mehrschichtiges künstliches neuronales Netz)",
            ],
            ["Obs", "Observation (Beobachtung des Umgebungszustands)"],
            ["PD-Regler", "Proportional-Differential-Regler"],
            ["PPO", "Proximal Policy Optimization (On-Policy-Algorithmus)"],
            ["Quat.", "Quaternion (vierdimensionale Darstellung einer Rotation)"],
            ["RL", "Reinforcement Learning (bestärkendes Lernen)"],
            ["SAC", "Soft Actor-Critic (Off-Policy-Algorithmus)"],
            ["SB3", "Stable-Baselines3 (Python-Bibliothek für Reinforcement Learning)"],
            ["Vel. / ω", "Velocity (lineare Geschwindigkeit) / Winkelgeschwindigkeit"],
            [
                "XML",
                "Extensible Markup Language (Auszeichnungssprache der MuJoCo-Szene)",
            ],
        ],
        [3.2, 11.8],
        font_size=9.2,
    )


# ---------------------------------------------------------------------------
# Dokumentaufbau
# ---------------------------------------------------------------------------


def build_document() -> None:
    doc = Document()
    configure_styles(doc)
    enable_update_fields_on_open(doc)

    # Abschnitt 1 (I): Inhaltsverzeichnis
    add_toc_page(doc)

    # Abschnitt 2 (1, 2, 3, ...): Eigentlicher Inhalt (Kapitel 1–5)
    content_section = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section_layout(content_section, pg_num_fmt="decimal", pg_num_start=1)

    # -----------------------------------------------------------------------
    # 1. Projektziel und Einordnung
    # -----------------------------------------------------------------------
    add_h1(doc, "1. Projektziel und Einordnung")

    add_h2(doc, "1.1 Motivation und Aufgabenstellung")
    add_body(
        doc,
        "Reinforcement Learning (RL) ermöglicht es autonomen Agenten, komplexe Bewegungs- und Regelungsaufgaben durch wiederholte Interaktion mit einer Umgebung eigenständig zu erlernen. Tischtennis eignet sich hierfür in besonderer Weise als anspruchsvolles Anwendungsbeispiel: Ein extrem leichter Ball mit einem Gewicht von 2,7 g und einem Durchmesser von 40 mm erfordert präzise Timing-Entscheidungen, hochfrequente Kontaktphysik und eine abgestimmte dreidimensionale Steuerung von Position und Schlägerorientierung.",
    )
    add_body(
        doc,
        "Ziel des Projekts „Table Tennis RL“ ist die Entwicklung einer physikalisch kalibrierten dreidimensionalen Tischtennissimulation auf Basis von MuJoCo und Gymnasium sowie das Training eines RL-Agenten mit Stable-Baselines3. Der Agent soll einen aus variablen Startpositionen fallenden beziehungsweise aufspringenden Ball regelkonform, zuverlässig und druckvoll über das Netz auf die gegnerische Tischhälfte schlagen. Eine kompakte Übersicht, Installationsanleitungen sowie animierte Videos der trainierten Agenten finden sich ergänzend in der README.md des Projekt-Repositories.",
    )

    add_h2(doc, "1.2 Anforderungen an Simulation und Agent")
    add_rich_bullet(
        doc,
        "Physikalisch plausible Kontakt- und Flugdynamik: ",
        "Modellierung eines nach offiziellen Maßen der International Table Tennis Federation (ITTF) dimensionierten Tischtennistisches (Länge 2,74 m, Breite 1,525 m, Höhe 0,76 m) inklusive Netz (15,25 cm), einem 40-mm-Ball und einem mehrschichtigen Schläger (179 g) mit realitätsnah kalibriertem Rücksprungverhalten.",
    )
    add_rich_bullet(
        doc,
        "Kontinuierliche Schlägerführung in sechs Freiheitsgraden: ",
        "Steuerung der Zielposition im dreidimensionalen Raum sowie der Schlägerorientierung über Einheits-Quaternionen, um Winkel, Schlaghärte und Spin-Übertragung gezielt zu beeinflussen.",
    )
    add_rich_bullet(
        doc,
        "Regelkonformes Verhalten ohne „Reward Hacking“: ",
        "Erlaubt ist genau ein Kontakt mit dem Schlägerblatt (Holz oder Beläge) bei höchstens einem Aufsprung auf der eigenen Hälfte. Unsaubere Grifftreffer, Mehrfachkontakte (Nachführen oder Jonglieren) sowie das Übergreifen über die gegnerische Tischhälfte sollen gezielt verhindert werden.",
    )
    add_rich_bullet(
        doc,
        "Reproduzierbarkeit und Beobachtbarkeit: ",
        "Deterministische Auswertbarkeit auf festen Test-Seeds, Speicherung von Checkpoints inklusive Replay Buffer sowie ein vom Training entkoppeltes Rendering für Live-Viewer und Offscreen-Videos.",
    )

    add_h2(doc, "1.3 Abgrenzung zum Vorversuch")
    add_body(
        doc,
        "Auf dem separaten Git-Branch „ball-fallen-lassen“ befindet sich ein früher, bewusst minimalistischer Vorversuch auf Basis von matplotlib (BallDrop). Darin sollte ein scheibenförmiger Agent in einem vereinfachten zweidimensionalen Feld lediglich unter einen herabfallenden, sich auch seitlich bewegenden Punkt fahren, bevor dieser den Boden erreicht. Ziel dieses Prototyps war ausschließlich das erste Kennenlernen des Zusammenspiels zwischen Gymnasium und Stable-Baselines3 – ohne die zusätzliche Komplexität einer dreidimensionalen Physiksimulation.",
    )
    add_body(
        doc,
        "Der Vorversuch lieferte drei zentrale Erkenntnisse, die direkt in das Hauptprojekt übernommen wurden: Erstens wurde die Grundstruktur einer eigenen Gymnasium-Umgebung (Beobachtungs- und Aktionsräume, Schrittlogik, Abbruchbedingung sowie vom Training getrennte Visualisierung) erprobt. Zweitens zeigte sich die Bedeutung einer sauberen Normierung der Eingaben: Da Positionen, Fallhöhe und Geschwindigkeiten in Rohform stark unterschiedliche Wertebereiche aufweisen (zum Beispiel eine Höhe bis 180 gegenüber seitlichen Geschwindigkeiten zwischen −5 und +5), wurden sämtliche Beobachtungen auf einen einheitlichen Bereich zwischen −1 und 1 (beziehungsweise 0 und 1 für die Höhe) skaliert, um ein stabiles Lernen des neuronalen Netzes zu ermöglichen. Drittens bewährte sich eine Kombination aus kleinem Annäherungs-Anreiz während der Episode und einer klaren Abschlussbelohnung beziehungsweise Strafe beim Treffen oder Verfehlen. Nach diesem erfolgreichen Funktionstest wurde der Prototyp bewusst abgeschlossen und durch die eigentliche MuJoCo-Umgebung abgelöst.",
    )

    # -----------------------------------------------------------------------
    # 2. Technologien und Systemarchitektur
    # -----------------------------------------------------------------------
    add_h1(doc, "2. Technologien und Systemarchitektur", page_break_before=True)

    add_h2(doc, "2.1 Eingesetzter Technologie-Stack")
    add_body(
        doc,
        "Die Softwarearchitektur stützt sich auf etablierte Open-Source-Bibliotheken aus den Bereichen Physiksimulation, Reinforcement Learning und wissenschaftliches Rechnen (definiert in pyproject.toml mit Hatchling als Build-Backend).",
    )
    add_styled_table(
        doc,
        ["Komponente", "Technologie", "Rolle im Projekt"],
        [
            [
                "Physik-Engine",
                "MuJoCo",
                "Dreidimensionale Starrkörper- und Kontaktphysik sowie integrierter Echtzeit-Viewer.",
            ],
            [
                "RL-Schnittstelle",
                "Gymnasium",
                "Standardisierte Schnittstelle zwischen Agent und Simulationsumgebung.",
            ],
            [
                "RL-Algorithmen",
                "Stable-Baselines3",
                "Training und Evaluation der Agenten mit Proximal Policy Optimization (PPO) und Soft Actor-Critic (SAC).",
            ],
            [
                "Numerik",
                "NumPy",
                "Vektor- und Quaternionen-Berechnungen sowie Normierung der Zustandsdaten.",
            ],
            [
                "Video-Export",
                "mediapy",
                "Speichern der gerenderten Einzelbilder als Videodatei.",
            ],
            [
                "Projektverwaltung",
                "Python 3.12 / Hatchling",
                "Paketstruktur und Verwaltung der Projektabhängigkeiten.",
            ],
        ],
        [3.2, 3.4, 8.4],
        font_size=8.8,
        caption="Tabelle 2-1: Übersicht des eingesetzten Technologie-Stacks und der jeweiligen Aufgaben im Projekt.",
        cell_pad_v=95,
    )
    add_body(
        doc,
        "Die in Tabelle 2-1 aufgeführten Komponenten sind bewusst modular gehalten: MuJoCo übernimmt ausschließlich die Physiksimulation, Gymnasium abstrahiert die Schnittstelle zum Agenten, und Stable-Baselines3 kapselt die Lernalgorithmen.",
    )

    add_h2(doc, "2.2 Zusammenspiel von Agent, Gymnasium und MuJoCo")
    add_figure(
        doc,
        "docs/figures/rl_diagram_spinningup.png",
        11.2,
        "2-1",
        "Agent–Environment-Interaktionsschleife im Reinforcement Learning",
        source_label="OpenAI Spinning Up in Deep RL",
        source_url="https://spinningup.openai.com/en/latest/spinningup/rl_intro.html#what-can-rl-do",
    )
    add_body(
        doc,
        "Grundlage des gesamten Projekts ist der klassische Regelkreis im Reinforcement Learning (Abbildung 2-1): In jedem diskreten Zeitschritt erhält der Agent von der Umgebung eine Beobachtung (Observation) des aktuellen Zustands, wählt daraufhin eine Aktion aus und übergibt sie an die Umgebung. Die Umgebung (das Gymnasium Environment TableTennisEnv) führt diese Aktion in der Physiksimulation aus und liefert anschließend den neuen Zustand sowie eine numerische Belohnung (Reward) an den Agenten zurück. Dieser Kreislauf wiederholt sich so lange, bis eine Abbruchbedingung erreicht ist und die Episode endet.",
    )

    add_figure(
        doc,
        "docs/figures/architecture_diagram.png",
        14.8,
        "2-2",
        "Systemarchitektur und Regelkreis von RL-Agent (30 Hz), Gymnasium Environment, PD-Regler und MuJoCo-Physik (20 kHz).",
    )
    add_body(
        doc,
        "Wie Abbildung 2-2 zeigt, trennt die Softwarearchitektur sauber zwischen der RL-Steuerungslogik im Gymnasium Environment (table_tennis.py) und der physikalischen Simulation (mujoco_simulation.py). Das Projekt ist über pyproject.toml als installierbares Python-Paket (Installation per „pip install -e .“) strukturiert und registriert die Umgebung unter der Kennung table_tennis_rl/TableTennis-v0.",
    )
    add_body(
        doc,
        "In jedem Entscheidungsschritt des Agenten (Aktionsfrequenz 30 Hz) wählt dieser auf Basis der aktuellen Beobachtung (Observation) eine normierte Aktion und übergibt sie an das Gymnasium Environment. Dieses skaliert die Werte in Zielposition und Ziel-Quaternion und reicht sie an den internen Proportional-Differential-Regler (PD-Regler) in mujoco_simulation.py weiter. Ein Quaternion ist dabei eine vierdimensionale mathematische Darstellung von Rotationen im dreidimensionalen Raum (bestehend aus einem Skalar- und einem dreidimensionalen Vektoranteil), die im Vergleich zu klassischen Euler-Winkeln keine Sprünge oder Blockaden (Gimbal Lock) aufweist. Der PD-Regler berechnet daraus fortlaufend Kräfte und Drehmomente, die den Schläger abhängig vom Abstand zur Zielpose beschleunigen (Proportionalanteil) und Überschwingen über die aktuelle Geschwindigkeit dämpfen (Differentialanteil), statt ihn unphysikalisch zu teleportieren. Als Aktion im Gymnasium-Loop werden somit Zielposition und Zielrotation des Schlägers vorgegeben.",
    )
    add_body(
        doc,
        "Während eines einzigen Gymnasium-Entscheidungsschritts durchläuft die Simulation rund 667 Physik-Teilschritte. In jedem dieser Teilschritte passt der selbst entwickelte PD-Regler die auf den Schläger wirkenden Kräfte und Drehmomente stetig neu an, um die vorgegebene Zielposition und Zielrotation möglichst genau zu erreichen. Anschließend berechnet die in MuJoCo integrierte Physik-Engine auf Basis dieser Vorgaben die eigentliche Starrkörper- und Kontaktbewegung und protokolliert sämtliche Ballkontakte über Flags. Das optionale Rendering (Video-Modus mit 60 Bildern pro Sekunde, kurz FPS, oder Echtzeit-Viewer) läuft vollständig entkoppelt vom 30-Hz-Takt, sodass im reinen Trainingsbetrieb kein Grafik-Overhead entsteht.",
    )

    add_h2(doc, "2.3 Physikalische Modellierung und Regelung")
    add_figure(
        doc,
        "assets/scene_overview.png",
        14.8,
        "2-3",
        "Gesamtansicht des ITTF-Tischtennistisches mit Netz (links) sowie Detailansicht des Schlägers und des Balls (rechts).",
    )
    add_body(
        doc,
        "Abbildung 2-3 zeigt die modellierte Szene: Sie ist im Format Extensible Markup Language (XML) direkt in mujoco_simulation.py definiert und arbeitet mit einem Zeitschritt von 0,05 ms (entspricht 20 kHz), damit der kleine, schnelle Ball bei Kollisionen nicht durch Tisch oder Schläger hindurchtritt. Unabhängig von der Zeitschrittweite berechnet innerhalb jedes einzelnen Zeitschritts der Newton-Solver (mit bis zu 50 Iterationen) die Kontakt- und Zwangsbedingungen numerisch, um realistische Rückstoßkräfte ohne gegenseitige Durchdringung zu bestimmen. Abmessungen und Massen orientieren sich an offiziellen ITTF-Standards (Tisch, Netz und Ball) sowie an typischen Messwerten aus der Praxis für Wettkampfschläger (Blattmaß etwa 150 mm × 157 mm, Gesamtmasse 179 g).",
    )

    add_styled_table(
        doc,
        [
            "Kontaktpaar (Ball mit …)",
            "Physikalische Konfiguration (MuJoCo)",
            "Einordnung für das Rewarding",
        ],
        [
            [
                "Tischplatte",
                "Niedrige Reibung und geringste Dämpfung aller Kontaktpaare (hoher Rückprall: 25,68 cm aus 30 cm Fallhöhe; ITTF-Richtwert: ca. 23 cm).",
                "Eigene Hälfte (x ≥ 0):\nAufsprungzähler (Abbruch ab 2. Aufsprung).\n\nGegnerische Hälfte (x < 0):\nHauptziel-Reward und Episodenende.",
            ],
            [
                "Rote und schwarze Beläge",
                "Hohe Reibung und harter, schneller Kontakt für effektive Spin-Übertragung beim Schlag.",
                "Regulärer Schlägerblatt-Kontakt (1. Kontakt positiv, jeder weitere stark bestraft).",
            ],
            [
                "Holzblatt",
                "Mittlere Reibung und harter Kontakt.",
                "Zählt ebenfalls als regulärer Schlägerblatt-Kontakt (wie Beläge).",
            ],
            [
                "Holzgriff",
                "Wie das Holzblatt konfiguriert, jedoch als eigenes Kontaktpaar definiert.",
                "Eigene Kontaktklasse zur gezielten Bestrafung unsauberer Grifftreffer.",
            ],
            [
                "Netz-Kollisionskörper",
                "Stark gedämpfter, weicher Kontakt, sodass der Ball beim Netztreffer realistisch abgebremst wird.",
                "Kein eigener Reward oder Abbruch (wirkt rein physikalisch).",
            ],
        ],
        [3.6, 5.7, 5.7],
        font_size=9.5,
        caption="Tabelle 2-2: MuJoCo-Kontaktpaare zwischen Ball und Spielfeldelementen sowie deren Einordnung für das Rewarding.",
        keep_together=True,
        cell_pad_v=95,
    )
    add_body(
        doc,
        "Die exakten Zahlenwerte der in Tabelle 2-2 zusammengefassten Kontaktpaare sind in mujoco_simulation.py im XML-Abschnitt <contact> hinterlegt. Zur groben Einordnung der dort genutzten MuJoCo-Parameter: solref steuert Kontaktdauer und Rückprall-Dämpfung, solimp beschreibt den Härteverlauf (Impedanz) beim Eindringen des Balls in die Oberfläche, und friction legt die Gleitreibung in tangentialer Richtung fest. Alle Paare verwenden außerdem condim = 3, sodass Normal- und Gleitreibung berücksichtigt werden (ohne zusätzliche Torsions- oder Rollreibung).",
    )

    add_body(
        doc,
        "Die Kalibrierung des Ball-Rücksprungs auf 25,68 cm aus 30 cm Fallhöhe erscheint zunächst etwas hoch gegenüber dem offiziellen ITTF-Richtwert für Tischplatten (Regel 2.1.3, Technical Leaflet T1: etwa 23 cm aus 30 cm Fallhöhe, Zulassungstoleranz 23 bis 26 cm). Eine Vergleichsmessung direkt in MuJoCo (measure_ball_bounce.py) zeigt jedoch, dass das Kontaktpaar selbst sinnvoll abgestimmt ist: Mit zugeschaltetem Luftwiderstand (Luftdichte 1,225 kg/m³, Widerstandsbeiwert ≈ 0,47) bremst dieser den 40-mm-Ball (2,7 g) bei 30 cm Fallhöhe um rund 1,9 cm auf etwa 23,8 cm ab und bringt ihn damit nah an den offiziellen Tischrichtwert. Die Abweichung entsteht also primär dadurch, dass MuJoCo standardmäßig im Vakuum rechnet. Dennoch wurde bewusst darauf verzichtet, Luftwiderstand isoliert zu ergänzen: Ohne den gekoppelten Magnus-Effekt – jene aerodynamische Querkraft, durch die ein rotierender Ball in Luft von seiner Flugbahn abgelenkt wird (etwa indem Topspin ihn schneller auf die Platte zieht) – entstünde ein physikalisch unvollständiges und potenziell irreführendes Flugverhalten. Erst bei größeren Fallhöhen fällt der fehlende Luftwiderstand deutlicher ins Gewicht (bei 100 cm Fallhöhe laut measure_ball_bounce.py rund 18 cm niedriger).",
    )
    add_body(
        doc,
        "Der Schläger besteht aus vier eigenständigen Kollisionsgeometrien mit einer Gesamtmasse von 179 g: einem ovalen Holzblatt (6 mm dick, 65 g), dem roten und dem schwarzen Belag (jeweils 2 mm dick und 46 g schwer) sowie dem Holzgriff (22 g). Ein zweistufiger PD-Regler steuert den frei beweglichen Schläger über externe Kräfte und Drehmomente.",
    )
    add_body(
        doc,
        "Hinweis zur Nachvollziehbarkeit: Die nachfolgende Ausgestaltung der Rotationsphysik und des PD-Reglers – einschließlich sämtlicher Verstärkungsfaktoren (k_{p}, k_{v}, k_{θ}, k_{ω}) sowie der Maximalgrenzen für Geschwindigkeit, Winkelgeschwindigkeit, Kraft und Drehmoment – wurde empirisch KI-unterstützt gewählt und im Quellcode ausführlich Zeile für Zeile dokumentiert. Alle Schritte wurden bestmöglich verstanden und nachvollzogen; ein vertieftes fachliches Wissen über Quaternionen und die Auslegung von Reglersystemen für eine abschließende kritische Einordnung fehlt jedoch (siehe Kapitel 6).",
    )

    # Gleichung (2-1): Wunschgeschwindigkeit des PD-Reglers
    add_omml_equation(
        doc,
        "<m:sSub><m:e><m:r><m:t>v</m:t></m:r></m:e><m:sub><m:r><m:t>ziel</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> = </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>v</m:t></m:r></m:e><m:sub><m:r><m:t>target</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> + </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>k</m:t></m:r></m:e><m:sub><m:r><m:t>p</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> · (</m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>p</m:t></m:r></m:e><m:sub><m:r><m:t>ziel</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> − </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>p</m:t></m:r></m:e><m:sub><m:r><m:t>ist</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t>)</m:t></m:r>",
        "2-1",
    )
    add_body(
        doc,
        "In Gleichung (2-1) ist zwischen zwei Geschwindigkeiten zu unterscheiden: v_{target} ist die optional direkt vom Agenten vorgegebene Zielgeschwindigkeit (in Training 4 abgeschaltet, also stets Null), während v_{ziel} die erst vom PD-Regler berechnete Wunschgeschwindigkeit ist, mit der sich der Schläger tatsächlich auf die Zielposition p_{ziel} zubewegen soll. Sie setzt sich aus v_{target} und der Positionsabweichung zwischen p_{ziel} und der aktuellen Schlägerposition p_{ist} zusammen, gewichtet mit dem Faktor k_{p} (4,0). Der Betrag von v_{ziel} wird dabei auf höchstens 8,0 m/s begrenzt. Darauf aufbauend bestimmt Gleichung (2-2) die anzuwendende Kraft F:",
    )

    # Gleichung (2-2): Kraftgesetz des PD-Reglers
    add_omml_equation(
        doc,
        "<m:r><m:t>F</m:t></m:r><m:r><m:t> = </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>m</m:t></m:r></m:e><m:sub><m:r><m:t>p</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> · </m:t></m:r>"
        "<m:d><m:e>"
        "<m:sSub><m:e><m:r><m:t>k</m:t></m:r></m:e><m:sub><m:r><m:t>v</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> · (</m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>v</m:t></m:r></m:e><m:sub><m:r><m:t>ziel</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> − </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>v</m:t></m:r></m:e><m:sub><m:r><m:t>ist</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t>) − </m:t></m:r><m:r><m:t>g</m:t></m:r>"
        "</m:e></m:d>",
        "2-2",
    )
    add_body(
        doc,
        "In Gleichung (2-2) bezeichnet m_{p} die Schlägermasse, k_{v} den Verstärkungsfaktor (45,0), v_{ist} die aktuelle Geschwindigkeit des Schlägers und g die Erdbeschleunigung zur Gravitationskompensation. Die resultierende Kraft F wird auf höchstens 20,0 N begrenzt.",
    )
    add_body(
        doc,
        "Für die Drehung des Schlägers gelten zwei zu Geschwindigkeit und Kraft analoge Größen: Die Winkelgeschwindigkeit ω gibt an, wie schnell und um welche Achse sich der Schläger dreht (Einheit rad/s). Das Drehmoment τ ist das Dreh-Gegenstück zur Kraft und beschreibt, wie stark der Schläger in eine Drehbewegung versetzt oder abgebremst wird (Einheit Nm). Als Erstes berechnet der Rotationsregler gemäß Gleichung (2-3) das Fehler-Quaternion:",
    )

    # Gleichung (2-3): Quaternion-Orientierungsfehler
    add_omml_equation(
        doc,
        "<m:sSub><m:e><m:r><m:t>q</m:t></m:r></m:e><m:sub><m:r><m:t>err</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> = </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>q</m:t></m:r></m:e><m:sub><m:r><m:t>ziel</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> ⊗ </m:t></m:r>"
        "<m:sSubSup><m:e><m:r><m:t>q</m:t></m:r></m:e><m:sub><m:r><m:t>ist</m:t></m:r></m:sub><m:sup><m:r><m:t>−1</m:t></m:r></m:sup></m:sSubSup>",
        "2-3",
    )
    add_body(
        doc,
        "In Gleichung (2-3) bezeichnet ⊗ das Hamilton-Produkt (die Quaternionen-Multiplikation), mit dem zwei dreidimensionale Drehungen zu einer Gesamtdrehung verknüpft werden. Das inverse Quaternion q_{ist}^{−1} entspricht der Umkehrdrehung der aktuellen Schlägerorientierung; kombiniert mit der Zielorientierung q_{ziel} ergibt sich die Differenzdrehung q_{err}, die den Schläger von der Ist- in die Zielausrichtung dreht.",
    )
    add_body(
        doc,
        "Ein Quaternion speichert eine Drehung als vier Zahlen: einen Skalarteil w und einen dreidimensionalen Vektoranteil v. Ist w negativ, werden alle vier Komponenten negiert – das stellt dieselbe Endausrichtung dar, wählt aber den kürzeren Drehweg (etwa 90° links statt 270° rechts). Anschließend liefert v die Drehachse und w den zugehörigen Drehwinkel; beides zusammen ergibt den dreidimensionalen Rotationsvektor e_{rot}. Analog zur Positionsregelung berechnen Gleichung (2-4) und Gleichung (2-5) daraus zweistufig das Drehmoment:",
    )

    # Gleichung (2-4): Wunsch-Winkelgeschwindigkeit
    add_omml_equation(
        doc,
        "<m:sSub><m:e><m:r><m:t>ω</m:t></m:r></m:e><m:sub><m:r><m:t>ziel</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> = </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>ω</m:t></m:r></m:e><m:sub><m:r><m:t>target</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> + </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>k</m:t></m:r></m:e><m:sub><m:r><m:t>θ</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> · </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>e</m:t></m:r></m:e><m:sub><m:r><m:t>rot</m:t></m:r></m:sub></m:sSub>",
        "2-4",
    )

    # Gleichung (2-5): Drehmoment des Rotationsreglers
    add_omml_equation(
        doc,
        "<m:r><m:t>τ = </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>k</m:t></m:r></m:e><m:sub><m:r><m:t>ω</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> · (</m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>ω</m:t></m:r></m:e><m:sub><m:r><m:t>ziel</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> − </m:t></m:r>"
        "<m:sSub><m:e><m:r><m:t>ω</m:t></m:r></m:e><m:sub><m:r><m:t>ist</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t>)</m:t></m:r>",
        "2-5",
    )
    add_body(
        doc,
        "In Gleichung (2-4) ist wie bei der Bewegung zwischen zwei Winkelgeschwindigkeiten zu unterscheiden: ω_{target} ist die optional direkt vom Agenten vorgegebene Ziel-Winkelgeschwindigkeit (in Training 4 abgeschaltet, also stets Null), während ω_{ziel} die erst vom PD-Regler berechnete Wunsch-Winkelgeschwindigkeit ist, mit der sich der Schläger tatsächlich in Richtung der Zielorientierung drehen soll. Sie ergibt sich aus ω_{target} und dem Orientierungsfehler e_{rot}, gewichtet mit dem Verstärkungsfaktor k_{θ} (4,0), und wird im Betrag auf höchstens 20,0 rad/s begrenzt. Gleichung (2-5) wandelt die Differenz zur aktuellen Winkelgeschwindigkeit ω_{ist} über den Faktor k_{ω} (0,05) in das Drehmoment τ um, das auf höchstens 0,5 Nm begrenzt ist. Die Reglerformel selbst berücksichtigt dabei bewusst nicht die unterschiedliche Trägheit des Schlägers in verschiedene Drehrichtungen (ein flacher Schläger lässt sich um die Griffachse deutlich leichter drehen als quer dazu); erst die Physik-Engine in MuJoCo wendet das berechnete Drehmoment τ anschließend auf die reale Massenverteilung des Schlägers an.",
    )

    add_h2(doc, "2.4 Observations-, Aktions- und Belohnungsdesign")
    add_body(
        doc,
        "Sämtliche Beobachtungen, die das Gymnasium Environment (TableTennisEnv) an den Agenten liefert, sowie alle Aktionen, die der Agent zurückgibt, werden als float32-Werte auf das Intervall [−1, 1] (beziehungsweise [0, 1] für die vertikale z-Koordinate) normiert und begrenzt, um die Konvergenz der neuronalen Netze zu stabilisieren. Der Gymnasium-Wrapper FlattenObservation führt dabei die vom Environment getrennten Dictionaries für Ball und Schläger zu einem flachen Eingangsvektor für den Agenten in Stable-Baselines3 zusammen.",
    )
    add_styled_table(
        doc,
        [
            "Teilsignal (Observation)",
            "Dim.",
            "Physikalischer Bereich",
            "Status in Training 4",
        ],
        [
            [
                "Ball-Position (x, y, z)",
                "3",
                "x ∈ [−3, 3], y ∈ [−2, 2], z ∈ [0, 3] m",
                "Aktiv",
            ],
            [
                "Ball-Geschwindigkeit",
                "3",
                "[−30, 30] m/s pro Achse",
                "Aktiv",
            ],
            [
                "Ball-Rotation (Spin)",
                "3",
                "[−500, 500] rad/s pro Achse",
                "Aktiv (Ball gesamt: 9D)",
            ],
            [
                "Schläger-Position",
                "3",
                "x ∈ [−4, 4], y ∈ [−3, 3], z ∈ [0, 4] m",
                "Aktiv",
            ],
            [
                "Schläger-Geschwindigkeit",
                "3",
                "[−8, 8] m/s pro Achse",
                "Aktiv",
            ],
            [
                "Schläger-Quaternion",
                "4",
                "Einheits-Quaternion [w, x, y, z]",
                "Aktiv (Schläger gesamt: 10D)",
            ],
            [
                "Schläger-Winkelgeschw.",
                "3",
                "[−20, 20] rad/s pro Achse",
                "Entfernt (in Training 3 aktiv)",
            ],
        ],
        [4.5, 1.3, 4.9, 4.3],
        font_size=8.6,
        caption="Tabelle 2-3: Observationsraum der finalen Konfiguration (19D) im Vergleich zu Training 3 (22D).",
        keep_together=True,
        cell_pad_v=95,
    )

    add_styled_table(
        doc,
        [
            "Teilsignal (Action)",
            "Dim.",
            "Physikalischer Bereich",
            "Status in Training 4",
        ],
        [
            [
                "Zielposition (x, y, z)",
                "3",
                "x ∈ [−4, 4], y ∈ [−3, 3], z ∈ [0, 4] m",
                "Aktiv",
            ],
            [
                "Ziel-Quaternion",
                "4",
                "Normiert [w, x, y, z]",
                "Aktiv (Action gesamt: 7D)",
            ],
            [
                "Ziel-Geschwindigkeit",
                "3",
                "[−8, 8] m/s pro Achse",
                "Entfernt (in Training 3 aktiv)",
            ],
            [
                "Ziel-Winkelgeschwindigkeit",
                "3",
                "[−20, 20] rad/s pro Achse",
                "Entfernt (in Training 3 aktiv)",
            ],
        ],
        [4.5, 1.3, 4.9, 4.3],
        font_size=8.6,
        caption="Tabelle 2-4: Aktionsraum der finalen Konfiguration (7D) im Vergleich zu Training 3 (13D).",
        keep_together=True,
        cell_pad_v=95,
    )

    add_body(
        doc,
        "Wie Tabelle 2-3 und Tabelle 2-4 zeigen, nutzt die finale Konfiguration eine 19-dimensionale Observation sowie einen siebendimensionalen Aktionsraum. Die vom Gymnasium Environment berechnete Belohnungsfunktion wurde bewusst schlank gehalten, damit der Agent das eigentliche Spielziel ohne unerwünschte Nebeneffekte verfolgt. Ab Training 3 wurde zudem der Trainingsalgorithmus auf Soft Actor-Critic (SAC) umgestellt, da dieses Verfahren im kontinuierlichen Aktionsraum bessere Ergebnisse versprach; gleichzeitig wurden alle Grundbelohnungen durch zehn geteilt, um eine ruhigere Wertskala zu erhalten.",
    )
    add_body(
        doc,
        "Die beiden folgenden Formeln zeigen vorab zwei einzelne Teilkomponenten der gesamten Belohnung. Gleichung (2-6) beschreibt den Bonus für Geschwindigkeit und Rotation beim Treffen der gegnerischen Tischhälfte, während Gleichung (2-7) die kleine Annäherungs-Strafe vor dem ersten Ballkontakt festlegt. Beide gehen anschließend in die Gesamtübersicht ein.",
    )

    # Gleichung (2-6): Echter Bruchstrich für Speed- und Spin-Bonus
    add_omml_equation(
        doc,
        "<m:sSub><m:e><m:r><m:t>r</m:t></m:r></m:e><m:sub><m:r><m:t>bonus</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> = </m:t></m:r>"
        "<m:f><m:num><m:r><m:t>‖</m:t></m:r><m:sSub><m:e><m:r><m:t>v</m:t></m:r></m:e><m:sub><m:r><m:t>Ball</m:t></m:r></m:sub></m:sSub><m:r><m:t>‖</m:t></m:r></m:num><m:den><m:r><m:t>15</m:t></m:r></m:den></m:f>"
        "<m:r><m:t> + </m:t></m:r>"
        "<m:f><m:num><m:r><m:t>‖</m:t></m:r><m:sSub><m:e><m:r><m:t>ω</m:t></m:r></m:e><m:sub><m:r><m:t>Ball</m:t></m:r></m:sub></m:sSub><m:r><m:t>‖</m:t></m:r></m:num><m:den><m:r><m:t>250</m:t></m:r></m:den></m:f>",
        "2-6",
    )

    # Gleichung (2-7): Echter Bruchstrich für Annäherungs-Shaping
    add_omml_equation(
        doc,
        "<m:sSub><m:e><m:r><m:t>r</m:t></m:r></m:e><m:sub><m:r><m:t>dist</m:t></m:r></m:sub></m:sSub>"
        "<m:r><m:t> = − </m:t></m:r>"
        "<m:f><m:num><m:r><m:t>d</m:t></m:r></m:num><m:den><m:r><m:t>30 · 10</m:t></m:r></m:den></m:f>"
        "<m:r><m:t> = − </m:t></m:r>"
        "<m:f><m:num><m:r><m:t>d</m:t></m:r></m:num><m:den><m:r><m:t>300</m:t></m:r></m:den></m:f>",
        "2-7",
    )

    add_body(
        doc,
        "In Gleichung (2-6) normiert die Division den Betrag der Ballgeschwindigkeit ‖v_{Ball}‖ (durch 15 m/s) beziehungsweise der Winkelgeschwindigkeit ‖ω_{Ball}‖ (durch 250 rad/s) auf realistische Maximalwerte aus Tests – die Belohnung selbst wird dabei nicht geclippt. In der Observation hingegen ist jeweils genau das Doppelte als Obergrenze hinterlegt (30 m/s beziehungsweise 500 rad/s), um Puffer für besonders harte Abpraller zu lassen; Werte darüber werden per np.clip auf [−1, 1] begrenzt. In Gleichung (2-7) steht d für den euklidischen Abstand zwischen Ball und Schläger; die Division durch 30 entspricht der Aktionsfrequenz in Hertz (Zeitnormierung pro Sekunde), und der zusätzliche Faktor 10 reduziert die gesamte Strafe auf die abgeschwächte Reward-Skala von Training 4.",
    )

    add_styled_table(
        doc,
        ["Ereignis / Bedingung", "Reward", "Häufigkeit", "Zweck im Lernprozess"],
        [
            [
                "Treffer gegnerische Hälfte",
                "+10,0",
                "Episodenende",
                "Hauptziel: regelkonformer Rückschlag übers Netz.",
            ],
            [
                "Geschwindigkeits- / Spin-Bonus",
                "Gleichung (2-6)",
                "Episodenende",
                "Anreiz für dynamische Schläge mit Rotation.",
            ],
            [
                "Erster Schlägerblatt-Kontakt",
                "+1,0",
                "Max. 1× / Episode",
                "Zwischenziel für Balltreffen (0,1 s Cooldown).",
            ],
            [
                "Annäherung vor erstem Kontakt",
                "Gleichung (2-7)",
                "Pro Step",
                "Dichtes Shaping zum Finden des Balls im Raum.",
            ],
            [
                "Treffer mit Holzgriff",
                "−1,0",
                "Pro Kontakt*",
                "Unterbindung unsauberer Grifftreffer (*0,1 s Cooldown).",
            ],
            [
                "Weiterer Schlägerkontakt (> 1)",
                "−10,0",
                "Pro Kontakt*",
                "Striktes Verbot von Nachführen und Doppelschlägen.",
            ],
            [
                "Schläger über gegner. Hälfte",
                "−1 / 30",
                "Pro Step (x < 0)",
                "Verhindert Nachfolgen über die Netzlinie.",
            ],
        ],
        [4.5, 2.5, 2.6, 5.4],
        font_size=8.2,
        caption="Tabelle 2-5: Vollständige Reward-Struktur in Training 4 (aus table_tennis.py).",
        keep_together=True,
    )
    add_body(
        doc,
        "Alle in Tabelle 2-5 aufgeführten Belohnungs- und Strafrichtlinien greifen zusammen, damit der Agent genau einen sauberen Schlag mit dem Schlägerblatt ausführt und dem Ball nach dem Treffer nicht über das Netz folgt.",
    )
    add_body(
        doc,
        "Eine Episode endet regulär (terminated = True), sobald mindestens eine der folgenden drei Abbruchbedingungen eintritt (ein künstliches Zeitlimit wird im finalen Stand nicht gesetzt; die frühere Spielfeldgrenzen-Bedingung wurde nach Training 1 entfernt):",
    )
    add_rich_bullet(
        doc,
        "Bodenkontakt: ",
        "Der Ball berührt den Boden unterhalb oder neben der Tischtennisplatte.",
    )
    add_rich_bullet(
        doc,
        "Treffer auf der gegnerischen Tischhälfte: ",
        "Der Ball berührt die Plattenoberfläche auf der Gegenseite (x < 0).",
    )
    add_rich_bullet(
        doc,
        "Zweiter Aufsprung auf der eigenen Hälfte: ",
        "Der Ball springt ein zweites Mal auf der eigenen Tischhälfte auf (zwischen zwei gezählten Kontakten gilt ein Cooldown von 0,1 s).",
    )

    # -----------------------------------------------------------------------
    # 3. Iterativer Projektverlauf
    # -----------------------------------------------------------------------
    add_h1(doc, "3. Iterativer Projektverlauf", page_break_before=True)

    add_h2(doc, "3.1 Entwicklung der Simulations- und Trainingsbasis")
    add_body(
        doc,
        "Die Projektentwicklung erfolgte inkrementell in zwei Hauptphasen. Zunächst wurde die MuJoCo-Szene aufgebaut, physikalisch kalibriert und mit dem PD-Regler sowie einer sauberen Gymnasium-Schnittstelle ausgestattet. Anschließend wurden die Agenten in vier aufeinander aufbauenden Experimenten trainiert. Nach jedem Lauf wurden Schwachstellen in den jeweiligen erkenntnisse.txt-Dateien festgehalten (abgelegt im checkpoints-Ordner zusammen mit den trainierten Zwischenständen) und gezielt in der nächsten Iteration adressiert.",
    )

    add_h2(doc, "3.2 Übersicht der vier Trainingsstufen")
    add_styled_table(
        doc,
        [
            "Stufe",
            "Algorithmus",
            "Startpose",
            "Obs",
            "Action",
            "Umfang (bester)",
            "Kernaussage",
        ],
        [
            [
                "Training 1",
                "PPO\n(1 Kern)",
                "Statisch",
                "12D",
                "3D",
                "300k\n(best: 260k)",
                "Machbarkeitsnachweis aus fester Startpose.",
            ],
            [
                "Training 2",
                "PPO\n(1 Kern)",
                "Zufällig",
                "12D",
                "3D",
                "3,04 Mio.\n(best: 2,75 Mio.)",
                "> 90 % Treffer, aber lange Dauer & Nachfolgen.",
            ],
            [
                "Training 3",
                "SAC\n(6 Kerne)",
                "Zufällig",
                "22D",
                "13D",
                "480k\n(abgebr.)",
                "0 % Treffer: 13D überfordert Exploration.",
            ],
            [
                "Training 4",
                "SAC\n(6 Kerne)",
                "Zufällig",
                "19D",
                "7D",
                "1,50 Mio.\n(best: 1,065 Mio.)",
                "90 % bei 450k; 100 % bei 1,065 Mio. Steps.",
            ],
        ],
        [2.0, 1.9, 1.6, 1.1, 1.2, 2.7, 4.5],
        font_size=8.1,
        caption="Tabelle 3-1: Gegenüberstellung der vier Trainingsstufen und des jeweils besten Checkpoints.",
        keep_together=True,
        cell_pad_v=95,
    )

    add_body(
        doc,
        "Tabelle 3-1 fasst den technischen Aufbau und den Trainingsumfang aller vier Stufen kompakt zusammen.",
    )

    p_repro = doc.add_paragraph()
    p_repro.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_repro.paragraph_format.line_spacing = 1.5
    p_repro.paragraph_format.space_before = Pt(0)
    p_repro.paragraph_format.space_after = Pt(16.5)
    r_rl = p_repro.add_run("Hinweis zur Reproduktion älterer Trainingsstufen: ")
    set_run_font(r_rl, size_pt=11.0, bold=True, color=NAVY)
    r_rt = p_repro.add_run(
        "Da sich Observations-, Aktions- und Reward-Definitionen zwischen den Stufen geändert haben, muss zum Ansehen oder Auswerten der Checkpoints von training-1 bis training-3 auf den zugehörigen Git-Commit gewechselt werden (2d28400 für Training 1, 511f862 für Training 2 und 8f5c7a9 für Training 3; Training 4 läuft direkt auf main). Außerdem ist nicht immer der letzte Checkpoint der beste, sondern train_260000_steps (Training 1), train_2750000_steps (Training 2) und train_1065000_steps (Training 4)."
    )
    set_run_font(r_rt, size_pt=11.0)

    add_h2(doc, "3.3 Detailanalyse der vier Trainingsläufe")

    add_h3(doc, "3.3.1 Training 1 – Statischer Start")
    add_body(
        doc,
        "Ziel war der Nachweis, dass PD-Regler, Kontaktphysik und Belohnungsfunktion grundsätzlich zusammenspielen. Ball und Schläger starteten an festen Positionen, während das Schlägerblatt senkrecht ausgerichtet war. Das Belohnungsschema führte rasch zu gültigen Rückschlägen. In der Nachbetrachtung wurden jedoch vier Defizite erkannt: fehlende Randomisierung der Startpositionen, keine Strafe für Grifftreffer, eine zu milde Strafe nur für den zweiten (nicht jeden weiteren) Schlägerkontakt sowie ein potenzieller Fehlanreiz durch die vorzeitige Beendigung bei Verlassen des Spielbereichs.",
    )

    add_h3(doc, "3.3.2 Training 2 – Zufällige Startpositionen")
    add_body(
        doc,
        "Auf Basis der ersten Erkenntnisse wurden zufällige Startbereiche für Ball und Schläger eingeführt, die Griffstrafe aktiviert, die Spielfeldgrenzen-Terminierung entfernt und die Strafe für jeden zusätzlichen Schlägerkontakt deutlich verschärft. Der Agent generalisierte erfolgreich auf über 90 % Trefferquote. Dennoch zeigten sich drei Grenzen: erstens eine geringe Effizienz auf einem einzelnen Prozessorkern, zweitens begrenzte Schlaghärte und Rotation durch das starre Blatt sowie drittens häufiges Nachfolgen des Schlägers über die Netzlinie.",
    )

    add_h3(doc, "3.3.3 Training 3 – Gescheiterter Vollausbau mit Soft Actor-Critic")
    add_body(
        doc,
        "Um Trainingsdauer und Dateneffizienz deutlich zu verbessern, wurde in Training 3 auf SAC umgestellt und die Simulation auf sechs Prozessorkernen parallelisiert. Anders als PPO legt SAC erlebte Schritte in einem sogenannten Replay Buffer (einem Zwischenspeicher für bis zu 200.000 vergangene Entscheidungsschritte) ab und lernt mehrfach aus älteren Erfahrungen, statt sie nach jedem Update zu verwerfen.",
    )
    add_body(
        doc,
        "Gleichzeitig wurden jedoch sämtliche Freiheitsgrade auf einmal freigeschaltet (22 Dimensionen in der Observation und dreizehn Aktionsdimensionen inklusive Ziel- und Winkelgeschwindigkeiten), die Belohnungsskala durch zehn geteilt sowie der Geschwindigkeits- und Spin-Bonus und die Netzübertritt-Strafe ergänzt. Dieser gleichzeitige Sprung auf dreizehn Aktionsdimensionen vergrößerte den Suchraum zu stark: Bis zu 480.000 Schritten fand der Agent keinerlei konsistente Strategie (0 % Plattentreffer) und sprang hektisch im Raum umher, weshalb der Lauf abgebrochen wurde.",
    )

    add_h3(doc, "3.3.4 Training 4 – Reduzierter Aktionsraum")
    add_figure(
        doc,
        "assets/training_comparison_chart.png",
        14.8,
        "3-1",
        "Deterministischer Lernkurven-Vergleich auf 30 festen Test-Seeds (direkt aus den Checkpoints ausgewertet).",
    )
    add_body(
        doc,
        "Die zentrale Erkenntnis aus Training 3 war, dass dreizehn Aktionsdimensionen die Exploration überfordern. Insbesondere die zusätzlichen Vorgaben für die lineare Zielgeschwindigkeit und die Ziel-Winkelgeschwindigkeit des Schlägers erschienen bei einer Aktionsfrequenz von 30 Hz redundant. Daher wurde der Aktionsraum auf sieben Dimensionen (Zielposition und Rotation) reduziert und die Schläger-Winkelgeschwindigkeit aus der Observation entfernt. Wie Abbildung 3-1 verdeutlicht, erreichte SAC bereits nach 450.000 Schritten eine Trefferquote von 90 % – rund sechsmal weniger Schritte als PPO in Training 2.",
    )

    add_h2(doc, "3.4 Abschließende Evaluation des finalen Modells")
    add_styled_table(
        doc,
        ["Metrik (100 feste Seeds)", "1.065.000 Steps", "1.485.000 Steps"],
        [
            [
                "Regelkonforme Treffer (gegnerische Platte)",
                EVAL_T4_1065["success"],
                EVAL_T4_1485["success"],
            ],
            [
                "Ballkontakte mit Schlägerblatt",
                EVAL_T4_1065["paddle_hits"],
                EVAL_T4_1485["paddle_hits"],
            ],
            [
                "Doppeltreffer (> 1 Kontakt)",
                EVAL_T4_1065["double_hits"],
                EVAL_T4_1485["double_hits"],
            ],
            [
                "Grifftreffer (Holzgriff)",
                EVAL_T4_1065["handle_hits"],
                EVAL_T4_1485["handle_hits"],
            ],
            [
                "Ø Gesamt-Reward pro Episode",
                EVAL_T4_1065["avg_reward"],
                EVAL_T4_1485["avg_reward"],
            ],
            [
                "Ø Aufprallgeschwindigkeit (Ball)",
                EVAL_T4_1065["avg_speed"],
                EVAL_T4_1485["avg_speed"],
            ],
            [
                "Ø Ball-Rotation / Spin beim Aufprall",
                EVAL_T4_1065["avg_spin"],
                EVAL_T4_1485["avg_spin"],
            ],
        ],
        [6.4, 4.3, 4.3],
        font_size=8.6,
        caption="Tabelle 3-2: Quantitative Abschlussevaluation der beiden besten SAC-Checkpoints aus Training 4.",
        keep_together=True,
        cell_pad_v=95,
    )

    add_figure(
        doc,
        "docs/figures/training4_sequence.png",
        14.6,
        "3-2",
        "Bewegungssequenz einer regulären Episode (Seed 12) des finalen SAC-Agenten (train_1065000_steps).",
    )
    add_body(
        doc,
        "Für eine belastbare Abschlussbewertung wurden die beiden besten Checkpoints aus Training 4 deterministisch über sac/evaluate-specific-checkpoint.py auf 100 festen Test-Seeds ausgewertet. Tabelle 3-2 zeigt, dass beide Modelle eine fehlerfreie Trefferquote von 100 % ohne Doppel- oder Grifftreffer erreichen. Abbildung 3-2 illustriert exemplarisch den Ablauf einer einzelnen regulären Episode.",
    )

    # -----------------------------------------------------------------------
    # 4. Herausforderungen und Lösungsansätze
    # -----------------------------------------------------------------------
    add_h1(doc, "4. Herausforderungen und Lösungsansätze", page_break_before=True)
    add_body(
        doc,
        "Im Projektverlauf traten mehrere typische Herausforderungen an der Schnittstelle von Physiksimulation und Reinforcement Learning auf. Die sechs wichtigsten Problemfelder werden im Folgenden strukturiert nach Problem, Ursache, Lösung und Ergebnis dargestellt.",
    )

    challenges = [
        (
            "4.1 Kontaktphysik und Zeitschritt-Kalibrierung",
            "Der kleine und leichte Tischtennisball (Radius 2 cm, Masse 2,7 g) neigt bei zu großen Zeitschritten zu instabilen Kollisionen oder Durchdringung der Tischplatte.",
            "Standard-Simulationsschritte sind für den sehr kurzen elastischen Kontakt des Balls zu grob. Kontaktparameter wie solref und solimp bestimmen das Rückprallverhalten maßgeblich.",
            "Absenkung des MuJoCo-Zeitschritts auf 0,05 ms (20 kHz). Zusätzlich erfolgte die gezielte Abstimmung sämtlicher Kontaktpaare, an denen der Tischtennisball beteiligt ist.",
            "Stabile, reproduzierbare Kollisionen ohne Durchtunneln sowie ein sinnvoll abgestimmter Kontakt: Im MuJoCo-Vakuum ergeben sich 25,68 cm Rücksprung aus 30 cm Fallhöhe; mit zugeschaltetem Luftwiderstand wären es rund 23,8 cm und damit nah am ITTF-Richtwert in Höhe von 23 cm (Messungen auf Basis von measure_ball_bounce.py). Auf isolierten Luftwiderstand wurde im Training bewusst verzichtet, da er ohne den gekoppelten Magnus-Effekt ein unvollständiges Flugverhalten erzeugen würde.",
        ),
        (
            "4.2 Dreidimensionale Orientierung über Quaternionen und Regelung",
            "Eine freie dreidimensionale Schlägerrotation muss sowohl physikalisch stabil als auch für das Training zuverlässig erlernbar dargestellt und über weiche, begrenzte Bewegungen statt Sprungbefehle geregelt werden.",
            "Klassische dreidimensionale Euler-Winkel führen zu Blockaden (Gimbal Lock) und harten Sprüngen an Winkelgrenzen. Vierdimensionale Quaternionen vermeiden diese Fehler, vergrößern aber gleichzeitig den Aktions- und Beobachtungsraum um eine zusätzliche Dimension und müssen stets auf Einheitslänge normiert sein.",
            "Durchgehende Verwendung normierter Einheits-Quaternionen (inklusive Abfangen von Nullvektoren) in Kombination mit dem zweistufigen PD-Regler, der den kürzesten Drehweg in begrenzte Drehmomente (maximal 0,5 Nm) umsetzt.",
            "Glatte, physikalisch begrenzte Schlägerbewegungen ohne Winkelblockaden oder Sprünge; der Agent nutzt die Schlägerneigung aktiv für druckvolle Schläge mit Rotation.",
        ),
        (
            "4.3 Vermeidung von „Reward Hacking“",
            "RL-Agenten finden konsequent Schlupflöcher in der Belohnungsfunktion: Im Projekt zeigte sich dies durch potenzielle Grifftreffer, mehrfaches Nachführen des Balls sowie Nachfolgen übers Netz.",
            "Unvollständig definierte Regeln und zu milde Strafen machen Regelverstöße lokal lohnender als einen sauberen Schlag.",
            "Einführung einer eigenen Kontaktklasse für den Holzgriff (−1,0), einer strengen Strafe für jeden weiteren Blattkontakt (−10,0) sowie einer kontinuierlichen Strafe für das Übergreifen über die gegnerische Tischhälfte (x < 0).",
            "Kein einziger Doppeltreffer und kein einziger Grifftreffer über 100 Test-Seeds im finalen Modell; der Schläger verbleibt sauber auf der eigenen Tischhälfte.",
        ),
        (
            "4.4 Effizienz und Parallelisierung (PPO im Vergleich zu SAC)",
            "PPO auf einem einzelnen Prozessorkern benötigte in Training 2 über drei Mio. Schritte und entsprechend lange Rechenzeit für eine stabile Generalisierung.",
            "On-Policy-Verfahren wie PPO verwerfen gesammelte Erfahrungen nach jedem Update, und ein einzelner Simulationsprozess nutzt Mehrkernprozessoren kaum aus.",
            "Umstieg auf das Off-Policy-Verfahren SAC mit einem Replay Buffer der letzten 200.000 Entscheidungsschritte. Darüber hinaus Parallelisierung über sechs Kerne mit SubprocVecEnv und synchrone Speicherung von Modell und Buffer.",
            "Deutlich höherer Simulationsdurchsatz und rund sechsmal bessere Effizienz: 90 % Trefferquote bereits nach 450.000 Schritten.",
        ),
        (
            "4.5 Problematik der Dimensionalität des Aktions- und Observationsraums",
            "In Training 3 erreichte SAC innerhalb von 480.000 Schritten keinerlei Plattentreffer und zeigte stark unruhiges Explorationsverhalten.",
            "Die gleichzeitige Ausweitung des Aktionsraums von drei auf dreizehn Dimensionen und des Observationsraums von zwölf auf 22 Dimensionen erhöhte die Zahl der Eingaben und Steuergrößen drastisch, die der Agent parallel verarbeiten und aufeinander abstimmen muss. Zudem waren die zusätzlichen Steuergrößen für die lineare Zielgeschwindigkeit und die Ziel-Winkelgeschwindigkeit bei einer Aktionsfrequenz von 30 Hz und dem eingesetzten PD-Regler redundant.",
            "Gezielte Reduktion des Aktionsraums auf sieben Dimensionen (Zielposition und Rotation) sowie Entfernung der Schläger-Winkelgeschwindigkeit aus der Observation (19 Dimensionen).",
            "Durchbruch in Training 4: ruhige, zielgerichtete Schlägerführung und eine Trefferquote von 100 % beim Checkpoint 1.065.000 Steps.",
        ),
        (
            "4.6 Entkopplung von Aktionsfrequenz und Rendering",
            "Das Training soll möglichst schnell ohne Grafikausgabe laufen, während Videos flüssig mit 60 FPS aufgenommen und Live-Ansichten im MuJoCo-Viewer in Echtzeit dargestellt werden sollen – ohne die Physik oder die Entscheidungen des Agenten zu beeinflussen.",
            "Der Agent trifft nur 30-mal pro Sekunde (30 Hz) eine neue Entscheidung – nimmt man genau dort ein Bild auf, erhält man höchstens 30 Bilder pro Sekunde statt flüssiger 60 FPS. Beim Live-Rendering im Viewer wiederum rechnet der Computer die Simulation oft deutlich schneller (oder auf schwacher Hardware langsamer) als die reale Zeit, sodass das Spielgeschehen ohne Synchronisation wie im Zeitraffer oder in Zeitlupe abläuft. Im Training hingegen wäre jede Bildberechnung unnötiger Rechenaufwand, der den Trainingsdurchsatz massiv bremst.",
            "Strikte Trennung über drei Rendering-Modi in TableTennisEnv und mujocoSimulation: Im Trainingsmodus (None) entfällt jede Bildberechnung; im Video-Modus werden Einzelbilder entkoppelt vom 30-Hz-Takt genau bei Erreichen des nächsten 60-FPS-Zeitpunkts aufgenommen; im Live-Modus (human) synchronisiert ein Echtzeit-Timer (perf_counter) den Viewer gegen die Simulationszeit.",
            "Voller Trainingsdurchsatz ohne Grafik-Overhead, flüssige und deterministisch reproduzierbare 60-FPS-Videos mit identischem Belohnungsverlauf wie im Trainingsmodus sowie eine ruhige Echtzeit-Ansicht im Live-Viewer.",
        ),
    ]

    for title, problem, cause, solution, result in challenges:
        add_h2(doc, title)
        add_rich_bullet(doc, "Problem: ", problem, space_after=4.0)
        add_rich_bullet(doc, "Ursache: ", cause, space_after=4.0)
        add_rich_bullet(doc, "Lösung: ", solution, space_after=4.0)
        add_rich_bullet(doc, "Ergebnis: ", result, space_after=10.0)

    # -----------------------------------------------------------------------
    # 5. Fazit und Ausblick
    # -----------------------------------------------------------------------
    add_h1(doc, "5. Fazit und Ausblick", page_break_before=True)

    add_h2(doc, "5.1 Zusammenfassung der Ergebnisse")
    add_body(
        doc,
        "Das Projektziel wurde vollständig erreicht: Mit „Table Tennis RL“ steht eine physikalisch kalibrierte, modular aufgebaute MuJoCo-Umgebung für Gymnasium zur Verfügung, in der ein autonomer SAC-Agent einen Tischtennisball aus zufälligen Startpositionen zu 100 % regelkonform (100 von 100 Test-Seeds ohne Doppel- oder Grifftreffer) über das Netz auf die gegnerische Tischhälfte schlägt. Mit einer mittleren Aufprallgeschwindigkeit von 11,86 m/s und einer Ballrotation von 102,4 rad/s nutzt das finale Modell die Schlägerführung aktiv für dynamische Schläge und bleibt sauber auf der eigenen Hälfte.",
    )
    add_body(
        doc,
        "Besonders wertvoll war das systematische, iterative Vorgehen: Erst die Kombination aus präziser Physikkalibrierung, strengem Belohnungsdesign gegen Reward Hacking, dem Wechsel auf parallelisiertes SAC sowie der bewussten Reduktion des Aktionsraums auf die wesentlichen sieben Freiheitsgrade führte zum Durchbruch.",
    )

    add_h2(doc, "5.2 Mögliche Erweiterungen")
    add_rich_bullet(
        doc,
        "Ankommende Bälle mit Startgeschwindigkeit und Spin: ",
        "Erweiterung von reset() um realistische Ballflugbahnen statt reinem Fallenlassen (die entsprechende Schnittstelle ist in set_ball_state in mujoco_simulation.py bereits vorbereitet).",
    )
    add_rich_bullet(
        doc,
        "Gezielte Ballplatzierung: ",
        "Aufnahme einer variablen Zielzone auf der gegnerischen Tischhälfte in Observation und Reward, um präzise Ecken- oder Linienschläge zu trainieren.",
    )
    add_rich_bullet(
        doc,
        "Feinjustierung von Spin und Schlagästhetik: ",
        "Behutsame Erhöhung des Spin-Bonus bei gleichbleibendem Geschwindigkeits-Bonus, verbunden mit der Kontrolle, ob die Schlägerbewegung realistisch und spielnah bleibt.",
    )
    add_rich_bullet(
        doc,
        "Self-Play und Gegner-Agent: ",
        "Einführung eines zweiten Schlägers auf der gegenüberliegenden Tischseite für vollständige Ballwechsel – im Vergleich zu den übrigen genannten Erweiterungen wäre dies eine deutlich umfangreichere und anspruchsvollere Änderung.",
    )

    # -----------------------------------------------------------------------
    # Abschnitt 3 (i, ii, ...): Besonderer Endteil – KI-Hinweis
    # -----------------------------------------------------------------------
    end_section = doc.add_section(WD_SECTION.NEW_PAGE)
    configure_section_layout(end_section, pg_num_fmt="lowerRoman", pg_num_start=1)

    add_h1(doc, "6. Verwendung von Künstlicher Intelligenz als Hilfsmittel")
    add_body(
        doc,
        "Im Rahmen dieses Projekts wurde Künstliche Intelligenz an geeigneten Stellen als Hilfsmittel eingesetzt. Zur Ideenfindung, Analyse, Konzeption, Problemdiagnose sowie zur Erstellung der Dokumentation kamen Large-Language-Model-Chatfenster (unter anderem Google Gemini, OpenAI ChatGPT und Anthropic Claude) sowie agentische Entwicklungswerkzeuge (unter anderem GitHub Copilot und Google Antigravity) zum Einsatz. Auf eine unkritische Übernahme von generiertem Code oder Dokumentationstexten wurde dabei konsequent verzichtet: Alle übernommenen Ergebnisse wurden zuvor vollständig nachvollzogen. Sowohl die README.md als auch diese Word-Projektdokumentation sowie sämtliche Skripte zum Erzeugen der Grafiken und Videos (mit Ausnahme der externen Abbildung 2-1 aus dem OpenAI-Tutorial „Spinning Up in Deep RL“) wurden vollständig mithilfe von KI erzeugt und anschließend inhaltlich geprüft und angepasst.",
    )
    p_exc = doc.add_paragraph()
    p_exc.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_exc.paragraph_format.line_spacing = 1.5
    p_exc.paragraph_format.space_before = Pt(4)
    p_exc.paragraph_format.space_after = Pt(4)
    r_exc = p_exc.add_run("Einzige Ausnahme:")
    set_run_font(r_exc, size_pt=11.0, bold=True, color=NAVY)
    add_rich_bullet(
        doc,
        "",
        "Bei der Konfiguration der Rotationsphysik und des PD-Reglers wurde der entsprechende Code zwar ausführlich Zeile für Zeile dokumentiert und bestmöglich nachvollzogen; ein vertieftes fachliches Verständnis von Quaternionen sowie der Auslegung von Reglersystemen für eine abschließende kritische Einordnung fehlt jedoch und hätte den Rahmen dieses Projekts deutlich überschritten.",
    )

    # Nachgelagerte Verzeichnisse (im selben Endabschnitt mit kleinen römischen Ziffern i, ii, ...)
    add_end_directories(doc)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_PATH)
    print(f"Dokument gespeichert: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_document()
