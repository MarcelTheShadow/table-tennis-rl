"""Erzeugt die Word-Projektdokumentation docs/Projektdokumentation_Table_Tennis_RL.docx.

Zielumfang: 8–9 Seiten (maximal 10 Seiten), DIN A4, ohne Deckblatt (wird separat ergänzt).
Enthält ein automatisches Word-Inhaltsverzeichnis (TOC \\o "1-3" mit updateFields=true),
nummerierte Überschriften (Überschrift 1–3), formatierte Tabellen, 4 eingebettete Abbildungen
sowie den inhaltlich und sprachlich mit der README.md synchronisierten KI-Hinweis.
"""

from pathlib import Path
import docx
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

# Farbpalette (abgestimmt auf die dunklen Grafiken in assets/ und docs/figures/)
NAVY = RGBColor(0x0F, 0x17, 0x2A)  # Primärfarbe / H1 / Tabellenkopf
SLATE_BLUE = RGBColor(0x1E, 0x3A, 0x5F)  # H2
SLATE_MID = RGBColor(0x33, 0x41, 0x55)  # H3 / Sekundärtext
BODY_COLOR = RGBColor(0x1E, 0x29, 0x3B)  # Fließtext
MUTED_COLOR = RGBColor(0x64, 0x74, 0x8B)  # Bildunterschrift / Kopf-/Fußzeile
ACCENT_HEX = "0F172A"
ZEBRA_HEX = "F1F5F9"
BORDER_HEX = "CBD5E1"
CALLOUT_BG_HEX = "F8FAFC"
CALLOUT_BORDER_HEX = "0EA5E9"

FONT_NAME = "Calibri"
OUTPUT_PATH = Path("docs/Projektdokumentation_Table_Tennis_RL.docx")

# Eval-Werte aus live Checkpoint-Auswertung (100 feste Seeds)
EVAL_T4_1065 = {
    "checkpoint": "train_1065000_steps",
    "success": "100 / 100 (100 %)",
    "paddle_hits": "100 / 100",
    "double_hits": "0",
    "handle_hits": "0",
    "avg_reward": "12,16",
    "avg_speed": "11,86 m/s (max. 13,54 m/s)",
    "avg_spin": "102,4 rad/s (max. 152,0 rad/s)",
}
EVAL_T4_1485 = {
    "checkpoint": "train_1485000_steps",
    "success": "100 / 100 (100 %)",
    "paddle_hits": "100 / 100",
    "double_hits": "0",
    "handle_hits": "0",
    "avg_reward": "12,14",
    "avg_speed": "11,49 m/s (max. 13,73 m/s)",
    "avg_spin": "100,4 rad/s (max. 128,1 rad/s)",
}


# ---------------------------------------------------------------------------
# XML-Hilfsfunktionen für Word-Styling
# ---------------------------------------------------------------------------


def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for child in list(tc_pr):
        if child.tag == qn("w:shd"):
            tc_pr.remove(child)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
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


def set_row_cant_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))


def add_bottom_border(
    paragraph, color: str = BORDER_HEX, sz: str = "6", space: str = "3"
) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="{space}" w:color="{color}"/>'
        f"</w:pBdr>"
    )
    p_pr.append(p_bdr)


def add_field(paragraph, field_instr: str, placeholder_text: str = "") -> None:
    run_begin = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_instr} "
    run_instr._r.append(instr)

    run_sep = paragraph.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    if placeholder_text:
        r = paragraph.add_run(placeholder_text)
        r.font.name = FONT_NAME
        r.font.size = Pt(9.5)
        r.font.color.rgb = MUTED_COLOR

    run_end = paragraph.add_run()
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
    run, size_pt=10.0, bold=False, italic=False, color=BODY_COLOR, name=FONT_NAME
) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


# ---------------------------------------------------------------------------
# Inhalts-Bausteine
# ---------------------------------------------------------------------------


def configure_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.1)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.1)
    section.right_margin = Cm(2.1)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(9.8)
    normal.font.color.rgb = BODY_COLOR
    normal.paragraph_format.line_spacing = 1.16
    normal.paragraph_format.space_after = Pt(4.5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    h1 = doc.styles["Heading 1"]
    h1.font.name = FONT_NAME
    h1.font.size = Pt(15.0)
    h1.font.bold = True
    h1.font.color.rgb = NAVY
    h1.paragraph_format.space_before = Pt(14)
    h1.paragraph_format.space_after = Pt(6)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    h2 = doc.styles["Heading 2"]
    h2.font.name = FONT_NAME
    h2.font.size = Pt(11.8)
    h2.font.bold = True
    h2.font.color.rgb = SLATE_BLUE
    h2.paragraph_format.space_before = Pt(10)
    h2.paragraph_format.space_after = Pt(3.5)
    h2.paragraph_format.keep_with_next = True
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    h3 = doc.styles["Heading 3"]
    h3.font.name = FONT_NAME
    h3.font.size = Pt(10.3)
    h3.font.bold = True
    h3.font.color.rgb = SLATE_MID
    h3.paragraph_format.space_before = Pt(7)
    h3.paragraph_format.space_after = Pt(2)
    h3.paragraph_format.keep_with_next = True
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    # Kopfzeile
    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_after = Pt(2)
    hrun = hp.add_run("Projektdokumentation – Table Tennis RL")
    set_run_font(hrun, size_pt=8.3, italic=True, color=MUTED_COLOR)
    add_bottom_border(hp, color=BORDER_HEX, sz="4", space="2")

    # Fußzeile mit Seitenzahl
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.paragraph_format.space_before = Pt(2)
    r_prefix = fp.add_run("Seite ")
    set_run_font(r_prefix, size_pt=8.5, color=MUTED_COLOR)
    add_field(fp, "PAGE", "1")
    r_mid = fp.add_run(" von ")
    set_run_font(r_mid, size_pt=8.5, color=MUTED_COLOR)
    add_field(fp, "NUMPAGES", "9")
    # Obere Linie in der Fußzeile
    p_pr = fp._p.get_or_add_pPr()
    p_pr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:top w:val="single" w:sz="4" w:space="2" w:color="{BORDER_HEX}"/></w:pBdr>'
        )
    )


def add_h1(doc: Document, text: str, page_break_before: bool = False):
    p = doc.add_heading(text, level=1)
    if page_break_before:
        p.paragraph_format.page_break_before = True
    add_bottom_border(p, color="0EA5E9", sz="10", space="2")
    return p


def add_h2(doc: Document, text: str):
    return doc.add_heading(text, level=2)


def add_h3(doc: Document, text: str):
    return doc.add_heading(text, level=3)


def add_body(doc: Document, text: str, space_after: float = 4.5):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    set_run_font(r, size_pt=9.6)
    return p


def add_rich_bullet(doc: Document, lead: str, text: str, space_after: float = 2.5):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.13
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if lead:
        r_lead = p.add_run(lead)
        set_run_font(r_lead, size_pt=9.4, bold=True, color=NAVY)
    r_text = p.add_run(text)
    set_run_font(r_text, size_pt=9.4)
    return p


def add_callout(
    doc: Document, title: str, text: str, border_hex: str = CALLOUT_BORDER_HEX
):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.8)
    set_cell_shading(cell, CALLOUT_BG_HEX)
    set_cell_margins(cell, top=90, bottom=90, left=150, right=140)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(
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
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.14
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    rt = p.add_run(f"{title} ")
    set_run_font(rt, size_pt=9.3, bold=True, color=NAVY)
    rb = p.add_run(text)
    set_run_font(rb, size_pt=9.3, color=BODY_COLOR)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    font_size: float = 8.4,
    caption: str | None = None,
):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    # Kopfzeile
    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    set_row_cant_split(hdr_row)
    for idx, (text, width_cm) in enumerate(zip(headers, col_widths_cm)):
        cell = hdr_row.cells[idx]
        cell.width = Cm(width_cm)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, ACCENT_HEX)
        set_cell_margins(cell, top=75, bottom=75, left=95, right=95)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        r = p.add_run(text)
        set_run_font(r, size_pt=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    # Datenzeilen
    for r_idx, row_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        set_row_cant_split(row)
        bg = ZEBRA_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, (text, width_cm) in enumerate(zip(row_data, col_widths_cm)):
            cell = row.cells[c_idx]
            cell.width = Cm(width_cm)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=95, right=95)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.10
            r = p.add_run(text)
            set_run_font(
                r,
                size_pt=font_size,
                bold=(c_idx == 0),
                color=(NAVY if c_idx == 0 else BODY_COLOR),
            )

    # Spaltenbreiten explizit im tblGrid setzen (für LibreOffice/Word-Treue)
    tbl_grid = tbl._tbl.tblGrid
    if tbl_grid is not None:
        for grid_col, width_cm in zip(tbl_grid.gridCol_lst, col_widths_cm):
            grid_col.set(qn("w:w"), str(int(width_cm * 567)))

    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_before = Pt(2.5)
        cp.paragraph_format.space_after = Pt(6)
        r = cp.add_run(caption)
        set_run_font(r, size_pt=8.2, italic=True, color=MUTED_COLOR)
    else:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4)

    return tbl


def add_figure(doc: Document, image_path: str, width_cm: float, caption: str) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(image_path, width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(1)
    p_cap.paragraph_format.space_after = Pt(7)
    r = p_cap.add_run(caption)
    set_run_font(r, size_pt=8.3, italic=True, color=MUTED_COLOR)


def add_toc_page(doc: Document) -> None:
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(10)
    r_title = p_title.add_run("Inhaltsverzeichnis")
    set_run_font(r_title, size_pt=17.0, bold=True, color=NAVY)
    add_bottom_border(p_title, color="0EA5E9", sz="12", space="4")

    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.space_before = Pt(4)
    p_toc.paragraph_format.space_after = Pt(12)
    p_toc.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_field(
        p_toc,
        'TOC \\o "1-3" \\h \\z \\u',
        "Bitte öffnen Sie das Dokument in Microsoft Word oder LibreOffice Writer und aktualisieren Sie dieses Feld (Rechtsklick → „Felder aktualisieren“), um das Inhaltsverzeichnis inklusive Seitenzahlen zu füllen.",
    )

    add_callout(
        doc,
        "Hinweis zum Dokument:",
        "Sämtliche technischen Daten, Messwerte und Abbildungen basieren unmittelbar auf dem aktuellen Stand des Projekt-Repositories table-tennis-rl (Stand: Commit 904528b).",
    )

    doc.add_page_break()


# ---------------------------------------------------------------------------
# Dokumentaufbau
# ---------------------------------------------------------------------------


def build_document() -> None:
    doc = Document()
    configure_styles(doc)
    enable_update_fields_on_open(doc)

    # Seite 1: Inhaltsverzeichnis
    add_toc_page(doc)

    # -----------------------------------------------------------------------
    # 1. Projektziel und Einordnung
    # -----------------------------------------------------------------------
    add_h1(doc, "1. Projektziel und Einordnung")

    add_h2(doc, "1.1 Motivation und Aufgabenstellung")
    add_body(
        doc,
        "Reinforcement Learning (RL) ermöglicht es autonomen Agenten, komplexe Bewegungs- und Regelungsaufgaben durch wiederholte Interaktion mit einer Umgebung eigenständig zu erlernen. Tischtennis eignet sich hierfür in besonderer Weise als anspruchsvolles Anwendungsbeispiel: Ein extrem leichter Ball (2,7 g, 40 mm Durchmesser) erfordert präzise Timing-Entscheidungen, hochfrequente Kontaktphysik und eine abgestimmte 3D-Steuerung von Position und Schlägerorientierung.",
    )
    add_body(
        doc,
        "Ziel des Projekts „Table Tennis RL“ ist die Entwicklung einer physikalisch kalibrierten 3D-Tischtennissimulation auf Basis von MuJoCo und Gymnasium sowie das Training eines RL-Agenten mit Stable-Baselines3. Der Agent soll einen aus variablen Startpositionen fallenden bzw. aufspringenden Ball regelkonform, zuverlässig und druckvoll über das Netz auf die gegnerische Tischhälfte schlagen.",
    )

    add_h2(doc, "1.2 Anforderungen an Simulation und Agent")
    add_rich_bullet(
        doc,
        "Physikalisch plausible Kontakt- und Flugdynamik: ",
        "Modellierung eines nach offiziellen ITTF-Maßen dimensionierten Tischtennistisches (2,74 × 1,525 × 0,76 m) inklusive Netz (15,25 cm), 40-mm-Ball und mehrschichtigem Schläger (179 g) mit realitätsnah kalibriertem Rücksprungverhalten.",
    )
    add_rich_bullet(
        doc,
        "Kontinuierliche 6-DoF-Schlägerführung: ",
        "Steuerung der Zielposition im 3D-Raum sowie der 3D-Schlägerorientierung über Einheits-Quaternionen, um Winkel, Schlaghärte und Spin-Übertragung gezielt zu beeinflussen.",
    )
    add_rich_bullet(
        doc,
        "Regelkonformes Verhalten ohne „Reward Hacking“: ",
        "Erlaubt ist genau ein Kontakt mit dem Schlägerblatt (Holz oder Beläge) bei höchstens einem Aufsprung auf der eigenen Hälfte. Unsaubere Grifftreffer, Mehrfachkontakte (Nachführen/Jonglieren) sowie das Übergreifen über die gegnerische Tischhälfte sollen gezielt verhindert werden.",
    )
    add_rich_bullet(
        doc,
        "Reproduzierbarkeit und Beobachtbarkeit: ",
        "Deterministische Auswertbarkeit auf festen Zufalls-Seeds, Checkpoint-Persistenz inklusive Replay Buffer sowie ein vom Training entkoppeltes Rendering für Live-Viewer und Offscreen-Videos.",
    )

    add_h2(doc, "1.3 Abgrenzung zum Vorversuch (ball-fallen-lassen)")
    add_body(
        doc,
        "Auf dem separaten Git-Branch „ball-fallen-lassen“ befindet sich ein früher, minimalistischer 2D-Vorversuch auf Basis von matplotlib (BallDrop). Darin bewegte sich ein scheibenförmiger Agent in der Ebene mit diskreten MultiDiscrete-Aktionen unter Einsatz von PPO und VecNormalize lediglich unter einen senkrecht herabfallenden Punkt. Dieser Prototyp diente ausschließlich zum ersten Kennenlernen von Gymnasium und Stable-Baselines3 und wurde vor Beginn der eigentlichen 3D-MuJoCo-Umgebung table-tennis-rl bewusst abgeschlossen.",
    )

    # -----------------------------------------------------------------------
    # 2. Technologien und Systemarchitektur
    # -----------------------------------------------------------------------
    add_h1(doc, "2. Technologien und Systemarchitektur")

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
                "3D-Starrkörper- und Kontaktphysik mit 0,05 ms Zeitschritt (20 kHz, Newton-Solver, 50 Iterationen) für stabile Kollisionen des leichten Balls.",
            ],
            [
                "RL-Schnittstelle",
                "Gymnasium",
                "Custom Environment table_tennis_rl/TableTennis-v0 mit normierten float32-Räumen ([-1, 1]) und FlattenObservation-Wrapper.",
            ],
            [
                "RL-Algorithmen",
                "Stable-Baselines3",
                "On-Policy-Baseline (PPO) sowie sample-effizientes Off-Policy-Training (SAC) inkl. SubprocVecEnv-Parallelisierung und Replay-Buffer-Checkpointing.",
            ],
            [
                "Numerik & Video",
                "NumPy & mediapy",
                "Quaternionen-Mathematik, Vektornormierung und entkoppeltes Offscreen-Video-Rendering (60 FPS) bzw. passiver Echtzeit-Viewer.",
            ],
            [
                "Projektverwaltung",
                "Python 3.12 / Hatchling",
                "Saubere Paketstruktur (src/table_tennis_rl/) und reproduzierbare Installation über pip install -e .",
            ],
        ],
        [3.3, 3.6, 9.9],
        font_size=8.4,
        caption="Tabelle 1: Übersicht des eingesetzten Technologie-Stacks und der jeweiligen Aufgaben im Projekt.",
    )

    add_h2(doc, "2.2 Zusammenspiel von Agent, Gymnasium und MuJoCo")
    add_body(
        doc,
        "Kern der Architektur ist die klare Trennung zwischen der RL-Steuerungslogik (src/table_tennis_rl/envs/table_tennis.py) und der physikalischen Simulation (src/table_tennis_rl/envs/mujoco_simulation.py). Pro env.step() – ausgeführt mit 30 Hz Aktionsfrequenz – sendet der Agent eine normierte Aktion an das Environment. Dieses skaliert die Werte in physikalische Zielgrößen (Zielposition und Ziel-Quaternion) und übergibt sie an einen internen PD-Regler in mujocoSimulation.",
    )
    add_figure(
        doc,
        "docs/figures/architecture_diagram.png",
        16.2,
        "Abbildung 1: Systemarchitektur und Regelkreis von RL-Agent (30 Hz), Gymnasium-Environment, PD-Regler und MuJoCo-Physik (20 kHz).",
    )
    add_body(
        doc,
        'Innerhalb eines einzigen env.step() führt MuJoCo rund 667 Substeps (1/30 s ÷ 0,00005 s) aus. Dabei werden die externen Kräfte und Drehmomente am Schläger kontinuierlich neu berechnet und sämtliche Ballkontakte über Flags protokolliert. Das optionale Rendering (render_mode="video" mit 60 FPS oder "human" in Echtzeit) ist vollständig vom 30-Hz-Takt entkoppelt, sodass im reinen Trainingsbetrieb (render_mode=None) kein Grafik-Overhead entsteht.',
    )

    add_h2(doc, "2.3 Physikalische Modellierung und PD-Regelung")
    add_body(
        doc,
        "Die gesamte 3D-Szene ist als MuJoCo-XML-Modell direkt in mujoco_simulation.py definiert. Tisch, Netz, Ball und Schläger orientieren sich an realen Größen- und Massenverhältnissen:",
    )
    add_figure(
        doc,
        "assets/scene_overview.png",
        16.2,
        "Abbildung 2: Gesamtansicht des ITTF-Tischtennistisches mit Netz (links) sowie Detailansicht des 4-Geom-Schlägers und des 40-mm-Balls (rechts).",
    )

    add_styled_table(
        doc,
        [
            "Kontaktpaar (Ball mit …)",
            "solref (Dauer, Dämpfung)",
            "solimp (d0, d_max, width)",
            "Reibung (μ₁, μ₂)",
            "Wirkung",
        ],
        [
            [
                "Tischplatte (table_top)",
                "0,004 / 0,024",
                "0,95 / 0,999 / 0,0005",
                "0,15 / 0,15",
                "Rücksprung 25,68 cm aus 30 cm (ITTF-Tisch: ~23 cm; etwas elastischer, da ohne Luftwiderstand).",
            ],
            [
                "Rote/schwarze Beläge",
                "0,001 / 0,05",
                "0,99 / 0,999 / 0,0001",
                "0,90 / 0,90",
                "Hohe Griffigkeit für effektive Spin-Übertragung beim Schlag.",
            ],
            [
                "Holzblatt (paddle_blade_wood)",
                "0,001 / 0,05",
                "0,99 / 0,999 / 0,0001",
                "0,30 / 0,30",
                "Geringere Reibung bei Kanten-/Holztreffern, zählt als Blattkontakt.",
            ],
            [
                "Holzgriff (paddle_handle_wood)",
                "0,001 / 0,05",
                "0,99 / 0,999 / 0,0001",
                "0,30 / 0,30",
                "Eigene Kontaktklasse zur gezielten Bestrafung von Grifftreffern.",
            ],
            [
                "Netz-Kollisionskörper",
                "0,010 / 1,00",
                "0,90 / 0,950 / 0,0010",
                "0,20 / 0,20",
                "Stark gedämpftes Abprallen beim Netztreffer (optisch aus 100 Kordeln).",
            ],
        ],
        [4.0, 2.7, 3.0, 2.1, 5.0],
        font_size=8.0,
        caption="Tabelle 2: Ausgewählte MuJoCo-Kontaktparameter (alle Paare mit condim = 3) für Tisch, Schläger und Netz.",
    )

    add_body(
        doc,
        "Die Kalibrierung des Ball-Rücksprungs auf 25,68 cm aus 30 cm Fallhöhe bildet allerdings nur eine Annäherung an den offiziellen ITTF-Standard: Laut ITTF-Regel 2.1.3 (Technical Leaflet T1) soll ein Standardball auf einer Tischtennisplatte aus 30 cm Fallhöhe auf etwa 23 cm zurückspringen (Zulassungstoleranz 23–26 cm); der ursprünglich als Zielbereich herangezogene Korridor von 24–26 cm gehört hingegen zum ITTF-Balltest auf einem Stahlblock (Technical Leaflet T3, 30,5 cm Fallhöhe). Hinzu kommt, dass MuJoCo standardmäßig weder Luftwiderstand noch Magnus-Effekt simuliert und das Feder-Dämpfer-Kontaktmodell bei größeren Fallhöhen leicht elastischer reagiert (45,02 cm aus 50 cm bzw. 86,66 cm aus 100 cm Fallhöhe). Der Ball springt daher etwas höher und energiereicher zurück als ein realer Tischtennisball in Luft.",
    )
    add_body(
        doc,
        "Der Schläger besteht aus vier eigenständigen Kollisionsgeometrien mit einer Gesamtmasse von 179 g: ovales Holzblatt (6 mm, 65 g), roter und schwarzer Belag (je 2 mm, je 46 g) sowie Holzgriff (100 mm, 22 g). Da der Schläger über ein Freejoint frei im Raum beweglich ist, steuert ein zweistufiger PD-Regler dessen Bewegung über Kräfte und Drehmomente (data.xfrc_applied):",
    )
    add_rich_bullet(
        doc,
        "Translationsregelung (Kraft): ",
        "Aus der Differenz zwischen Ziel- und Ist-Position wird eine Wunschgeschwindigkeit abgeleitet (Verstärkung 4,0, begrenzt auf 8,0 m/s). Aus dem Geschwindigkeitsfehler folgt die Wunschbeschleunigung (Faktor 45,0). Multipliziert mit der Schlägermasse und inklusive Gravitationskompensation (-g) ergibt sich die anzuwendende Kraft, begrenzt auf maximal 20,0 N.",
    )
    add_rich_bullet(
        doc,
        "Rotationsregelung (Drehmoment): ",
        "Zwischen Ziel- und aktuellem Einheits-Quaternion wird über die Quaternionen-Multiplikation (q_err = q_target · q_current⁻¹) der kürzeste 3D-Rotationsfehler berechnet (Negation bei negativem Skalarteil). Dieser speist eine begrenzte Wunsch-Winkelgeschwindigkeit (Faktor 4,0, max. 20,0 rad/s) und schließlich das Drehmoment (Faktor 0,05, begrenzt auf 0,5 Nm).",
    )

    add_h2(doc, "2.4 Observations-, Aktions- und Belohnungsdesign")
    add_body(
        doc,
        "Sämtliche Eingaben und Ausgaben des Environments werden in float32 auf das Intervall [-1, 1] (bzw. [0, 1] für die vertikale z-Koordinate) normiert und geclippt, um die Konvergenz der neuronalen Netze zu stabilisieren. Die finale Konfiguration (Training 4) verwendet eine 19-dimensionale Observation (via FlattenObservation zusammengefasst) und einen 7-dimensionalen Aktionsraum.",
    )

    add_styled_table(
        doc,
        [
            "Raum / Teilsignal",
            "Dimension",
            "Physikalischer Bereich",
            "Normierter Raum",
            "Verwendung in Training 4",
        ],
        [
            [
                "Obs: Ball-Position (x, y, z)",
                "3D",
                "x∈[-3,3], y∈[-2,2], z∈[0,3] m",
                "[-1, 1] / [0, 1]",
                "Aktiv (9D Ball-Observation gesamt)",
            ],
            [
                "Obs: Ball-Geschwindigkeit",
                "3D",
                "[-30, 30] m/s pro Achse",
                "[-1, 1]",
                "Aktiv (Puffer für schnelle Abpraller)",
            ],
            [
                "Obs: Ball-Rotation (Spin)",
                "3D",
                "[-500, 500] rad/s pro Achse",
                "[-1, 1]",
                "Aktiv",
            ],
            [
                "Obs: Schläger-Position",
                "3D",
                "x∈[-4,4], y∈[-3,3], z∈[0,4] m",
                "[-1, 1] / [0, 1]",
                "Aktiv (10D Schläger-Observation gesamt)",
            ],
            [
                "Obs: Schläger-Geschwindigkeit",
                "3D",
                "[-8, 8] m/s pro Achse",
                "[-1, 1]",
                "Aktiv",
            ],
            [
                "Obs: Schläger-Rotation (Quat.)",
                "4D",
                "Einheits-Quaternion [w,x,y,z]",
                "[-1, 1]",
                "Aktiv",
            ],
            [
                "Obs: Schläger-Winkelgeschw.",
                "3D",
                "[-20, 20] rad/s pro Achse",
                "[-1, 1]",
                "In Training 4 entfernt (in Training 3 aktiv)",
            ],
            [
                "Action: Zielposition (x, y, z)",
                "3D",
                "x∈[-4,4], y∈[-3,3], z∈[0,4] m",
                "[-1, 1] / [0, 1]",
                "Aktiv (7D Action gesamt)",
            ],
            [
                "Action: Ziel-Rotation (Quat.)",
                "4D",
                "Normiertes Quaternion [w,x,y,z]",
                "[-1, 1]",
                "Aktiv (Nullvektor → Identität [1,0,0,0])",
            ],
            [
                "Action: Ziel-Vel. & Ziel-ω",
                "6D",
                "[-8,8] m/s · [-20,20] rad/s",
                "[-1, 1]",
                "In Training 4 entfernt (in Training 3 aktiv)",
            ],
        ],
        [4.1, 1.8, 4.1, 2.5, 4.3],
        font_size=7.9,
        caption="Tabelle 3: Normierte Observations- und Aktionsräume der finalen Konfiguration (19D / 7D) im Vergleich zur 22D/13D-Variante aus Training 3.",
    )

    add_body(
        doc,
        "Die Belohnungsfunktion (Reward) wurde so schlank und konkret wie möglich gehalten, damit der Agent das eigentliche Spielziel ohne unerwünschte Nebeneffekte verfolgt. Um eine ruhigere Wertskala für SAC zu erhalten, wurden ab Training 3 sämtliche Grundbelohnungen gegenüber Training 1/2 durch 10 geteilt. Eine Episode endet (terminated), sobald der Ball den Boden oder die gegnerische Tischhälfte berührt oder zum zweiten Mal auf der eigenen Hälfte aufspringt.",
    )

    add_styled_table(
        doc,
        [
            "Ereignis / Bedingung",
            "Reward (Training 4)",
            "Häufigkeit",
            "Zweck im Lernprozess",
        ],
        [
            [
                "Treffer gegnerische Tischhälfte",
                "+10,0",
                "Episodenende",
                "Hauptziel: regelkonformer Rückschlag übers Netz.",
            ],
            [
                "Geschwindigkeits-Bonus bei Treffer",
                "+ ||v_ball|| / 15",
                "Episodenende",
                "Anreiz für dynamische, schnelle Schläge.",
            ],
            [
                "Spin-Bonus bei Treffer",
                "+ ||ω_ball|| / 250",
                "Episodenende",
                "Anreiz für Rotation und kontrollierte Blattneigung.",
            ],
            [
                "Erster Schlägerblatt-Kontakt",
                "+1,0",
                "Max. 1× / Episode",
                "Zwischenziel für zuverlässiges Balltreffen (0,1 s Cooldown).",
            ],
            [
                "Annäherung vor erstem Kontakt",
                "− (d / 30) / 10",
                "Pro Step (hits = 0)",
                "Dichtes Shaping zum Finden des Balls im 3D-Raum.",
            ],
            [
                "Treffer mit Holzgriff",
                "−1,0",
                "Pro Kontakt*",
                "Unterbindung unsauberer Grifftreffer (*0,1 s Cooldown).",
            ],
            [
                "Zusätzlicher Schlägerkontakt (> 1)",
                "−10,0",
                "Pro Kontakt*",
                "Striktes Verbot von Nachführen/Doppelschlägen.",
            ],
            [
                "Schläger über gegnerischer Hälfte",
                "−1 / 30",
                "Pro Step (x < 0)",
                "Verhindert Übergreifen/Nachfolgen über die Netzlinie.",
            ],
        ],
        [4.8, 2.7, 2.8, 6.5],
        font_size=8.0,
        caption="Tabelle 4: Vollständige Reward-Struktur in Training 4 (aus src/table_tennis_rl/envs/table_tennis.py).",
    )

    # -----------------------------------------------------------------------
    # 3. Iterativer Projektverlauf
    # -----------------------------------------------------------------------
    add_h1(doc, "3. Iterativer Projektverlauf", page_break_before=True)

    add_h2(doc, "3.1 Entwicklung der Simulations- und Trainingsbasis")
    add_body(
        doc,
        "Die Projektentwicklung erfolgte inkrementell in zwei Hauptphasen. Zunächst wurde die MuJoCo-Szene aufgebaut (Tisch, Netz, Ball, 4-Geom-Schläger), physikalisch kalibriert (25,68 cm Rücksprung aus 30 cm Fallhöhe) und mit dem PD-Regler sowie einer sauberen Gymnasium-API ausgestattet. Anschließend wurden die Agenten in vier aufeinander aufbauenden Experimenten (checkpoints/training-1 bis checkpoints/training-4) trainiert. Nach jedem Lauf wurden Schwachstellen in den jeweiligen erkenntnisse.txt-Dateien festgehalten und gezielt in der nächsten Iteration adressiert.",
    )

    add_h2(doc, "3.2 Übersicht der vier Trainingsstufen")
    add_styled_table(
        doc,
        [
            "Stufe",
            "Algorithmus & Setup",
            "Startpositionen",
            "Obs / Action",
            "Umfang",
            "Ergebnis & Kernaussage",
        ],
        [
            [
                "Training 1\n(bc00d8f)",
                "PPO\n(1 CPU-Kern)",
                "Statisch\n(fixe Startpose)",
                "12D / 3D\n(Pos, fixe Rot.)",
                "300k Steps\n(best: 260k)",
                "Proof of Concept: Zuverlässiger Rückschlag aus fester Pose.",
            ],
            [
                "Training 2\n(ea3fb75)",
                "PPO\n(1 CPU-Kern)",
                "Zufällig\n(variabler Bereich)",
                "12D / 3D\n(Pos, fixe Rot.)",
                "3,04M Steps\n(best: 2,75M)",
                "> 90 % Trefferquote, aber lange Trainingsdauer & Nachfolgen übers Netz.",
            ],
            [
                "Training 3\n(1f96760)",
                "SAC (6 Kerne,\nSubprocVecEnv)",
                "Zufällig\n(wie Training 2)",
                "22D / 13D\n(alle DoF aktiv)",
                "480k Steps\n(abgebr.)",
                "0 % Plattentreffer: 13D-Aktionsraum überfordert Exploration.",
            ],
            [
                "Training 4\n(main)",
                "SAC (6 Kerne,\nSubprocVecEnv)",
                "Zufällig\n(wie Training 2)",
                "19D / 7D\n(Pos + Quat.)",
                "1,50M Steps\n(best: 1,065M)",
                "90 % bei 450k Steps; 100 % (100/100 Seeds) bei 1,065M Steps.",
            ],
        ],
        [2.0, 2.7, 2.6, 2.4, 1.9, 5.2],
        font_size=8.0,
        caption="Tabelle 5: Gegenüberstellung der vier iterativen Trainingsstufen inkl. zugehöriger Git-Commits und jeweils bestem Checkpoint.",
    )

    add_callout(
        doc,
        "Hinweis zur Reproduktion älterer Trainingsstufen:",
        "Da sich Observations-, Aktions- und Reward-Definitionen zwischen den Stufen geändert haben, muss zum Ansehen oder Auswerten der Checkpoints von training-1 bis training-3 auf den jeweils zugehörigen Git-Commit gewechselt werden (bc00d8f für Training 1, ea3fb75 für Training 2, 1f96760 für Training 3; Training 4 läuft direkt auf dem aktuellen Stand main). Zudem ist nicht immer der letzte gespeicherte Checkpoint der beste, sondern train_260000_steps (Training 1), train_2750000_steps (Training 2) und train_1065000_steps (Training 4).",
    )

    add_h2(doc, "3.3 Detailanalyse: Training 1 bis Training 4")

    add_h3(doc, "Training 1 – Proof of Concept mit statischem Start (PPO, 300k Steps)")
    add_body(
        doc,
        "Ziel war der Nachweis, dass PD-Regler, Kontaktphysik und Reward-Shaping grundsätzlich zusammenspielen. Ball (0,5; 0,25; 1,5 m) und Schläger (1,5; 0,0; 0,9 m) starteten fix, während das Schlägerblatt senkrecht arretiert war (3D-Aktion). Das Reward-Schema (+100 gegnerische Platte, +10 erster Kontakt, −10 zweiter Kontakt oder out_of_bounds) führte rasch zu gültigen Rückschlägen. In der Nachbetrachtung wurden jedoch vier Defizite identifiziert: fehlende Randomisierung der Startpositionen, keine Strafe für Grifftreffer, eine zu schwache Strafe lediglich für den zweiten (nicht jeden weiteren) Schlägerkontakt sowie ein potenzieller Fehlanreiz durch die out_of_bounds-Terminierung bei schnellen Bällen.",
    )

    add_h3(
        doc,
        "Training 2 – Generalisierung auf zufällige Startpositionen (PPO, 3,04M Steps)",
    )
    add_body(
        doc,
        "Auf Basis von Training 1 wurden zufällige Startbereiche für Ball (x∈[0,3; 1,3], y∈[−0,7; 0,7], z∈[1,4; 2,5] m) und Schläger (x∈[1,62; 1,85], y∈[−0,6; 0,6], z∈[1,15; 1,5] m) eingeführt, die Griffstrafe aktiviert (−10), out_of_bounds entfernt und die Strafe für jeden zusätzlichen Schlägerkontakt auf −100 verschärft. Der PPO-Agent generalisierte erfolgreich auf über 90 % Trefferquote. Dennoch zeigten sich drei Grenzen: (1) geringe Sample-Effizienz auf einem CPU-Kern (über 3 Mio. Steps), (2) fehlende Schlaghärte und Spin-Kontrolle durch das starre Schlägerblatt sowie (3) häufiges Nachfolgen des Schlägers über die Netzlinie nach dem Schlag.",
    )

    add_h3(
        doc,
        "Training 3 – Vollausbau mit SAC und 6 CPU-Kernen (480k Steps, abgebrochen)",
    )
    add_body(
        doc,
        "Um die Trainingsgeschwindigkeit zu erhöhen, erfolgte der Wechsel von On-Policy-PPO auf Off-Policy-SAC (Replay Buffer: 200.000 Transitions) in Kombination mit SubprocVecEnv auf 6 CPU-Kernen (gradient_steps = 6, automatisches Replay-Buffer-Checkpointing). Im Vergleich zu PPO kann SAC bereits gesammelte Erfahrungen aus dem Replay Buffer vielfach wiederverwenden, was eine deutlich höhere Sample-Effizienz verspricht. Gleichzeitig wurden jedoch sämtliche Freiheitsgrade auf einmal freigeschaltet (22D-Observation, 13D-Action aus Position, Geschwindigkeit, Quaternion und Winkelgeschwindigkeit), die Reward-Skala durch 10 geteilt sowie Speed-/Spin-Bonus und Netzübertritt-Strafe ergänzt. Der Agent fand bis 480k Steps keine konsistente Schlagstrategie (0 % Plattentreffer) und sprang hektisch im Raum umher. Der Lauf wurde daher als nicht erfolgversprechend abgebrochen.",
    )

    add_h3(
        doc, "Training 4 – Durchbruch durch Aktionsraum-Reduktion (SAC, 1,50M Steps)"
    )
    add_body(
        doc,
        "Die zentrale Hypothese aus Training 3 war nicht ein Versagen von SAC, sondern die Überforderung der Exploration durch 13 Aktionsdimensionen – insbesondere die bei 30 Hz Aktionsfrequenz redundanten Ziel- und Winkelgeschwindigkeiten. In Training 4 wurde daher ausschließlich der Aktionsraum auf 7D (3D-Zielposition + 4D-Quaternion) fokussiert und die Schläger-Winkelgeschwindigkeit aus der Observation entfernt (19D). Das Ergebnis bestätigte die Hypothese eindrucksvoll: Bereits nach 450.000 Steps erreichte SAC eine Trefferquote von 90 % – rund 6× schneller (in Environment-Steps) als PPO in Training 2.",
    )

    add_figure(
        doc,
        "assets/training_comparison_chart.png",
        16.2,
        "Abbildung 3: Deterministischer Lernkurven-Vergleich auf 30 festen Zufalls-Seeds (live aus den Checkpoints via asset-scripts/plot_learning_curves.py).",
    )

    add_h2(doc, "3.4 Abschließende Evaluation des finalen Modells")
    add_body(
        doc,
        "Für eine belastbare Abschlussbewertung wurden die besten Checkpoints aus Training 4 (train_1065000_steps und train_1485000_steps) deterministisch über src/agents/sac/evaluate-specific-checkpoint.py auf 100 festen Zufalls-Seeds ohne Auto-Reset ausgewertet. Abbildung 4 zeigt exemplarisch den Ablauf einer einzelnen Episode (Seed 0).",
    )

    add_styled_table(
        doc,
        [
            "Metrik (100 feste Seeds)",
            "Training 4 · 1.065.000 Steps",
            "Training 4 · 1.485.000 Steps",
        ],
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
                "Grifftreffer (paddle_handle_wood)",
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
        [6.4, 5.2, 5.2],
        font_size=8.3,
        caption="Tabelle 6: Quantitative Abschlussevaluation der beiden besten SAC-Checkpoints aus Training 4 auf 100 festen Seeds.",
    )

    add_figure(
        doc,
        "docs/figures/training4_sequence.png",
        15.6,
        "Abbildung 4: Bewegungssequenz (4 Einzelbilder) einer regulären Episode (Seed 0) des finalen SAC-Agenten (train_1065000_steps).",
    )

    # -----------------------------------------------------------------------
    # 4. Herausforderungen und Lösungsansätze
    # -----------------------------------------------------------------------
    add_h1(doc, "4. Herausforderungen und Lösungsansätze")
    add_body(
        doc,
        "Im Projektverlauf traten mehrere typische Herausforderungen an der Schnittstelle von Physiksimulation und Reinforcement Learning auf. Die sechs wichtigsten Problemfelder werden im Folgenden jeweils nach Problem, Ursache, Lösung und Ergebnis zusammengefasst.",
    )

    challenges = [
        (
            "4.1 Kontaktphysik und Zeitschritt-Kalibrierung",
            "Der sehr kleine und leichte Tischtennisball (r = 2 cm, m = 2,7 g) neigt bei zu großen Zeitschritten zu instabilen Kollisionen, unrealistischem Energiegewinn oder Durchdringung der Tischplatte.",
            "Standard-Simulationsschritte (z. B. 2–5 ms) sind für den kurzen elastischen Kontakt des Balls zu grob; zudem bestimmen solref und solimp maßgeblich die Rückprallhöhe.",
            "Absenkung des MuJoCo-Zeitschritts auf 0,05 ms (20 kHz, Newton-Solver mit 50 Iterationen) und gezielte Kalibrierung der Kontaktpaare zwischen Ball und Platte.",
            "Stabile Kollisionen ohne Durchtunneln und ein konsistenter Rücksprung von 25,68 cm aus 30 cm Fallhöhe – allerdings leicht oberhalb des ITTF-Tischrichtwerts (~23 cm) und wegen fehlendem Luftwiderstand sowie Feder-Dämpfer-Dynamik bei größeren Fallhöhen (z. B. 86,66 cm aus 100 cm) etwas elastischer als in der Realität.",
        ),
        (
            "4.2 3D-Orientierung über Quaternionen und PD-Regelung",
            "Freie 3D-Schlägerrotationen sind über Euler-Winkel fehleranfällig (Gimbal Lock, Unstetigkeiten) und lassen sich nicht direkt als Sprungbefehle an die Physik übergeben.",
            "Unstetige Winkelrepräsentationen erzeugen harte Sprünge im Aktionsraum und überfordern das Policy-Netz.",
            "Durchgehende Nutzung normierter Einheits-Quaternionen [w, x, y, z] (inkl. Absicherung gegen Nullvektoren) sowie ein zweistufiger PD-Regler, der den kürzesten Rotationsfehler (q_target · q_current⁻¹) in begrenzte Drehmomente (≤ 0,5 Nm) umsetzt.",
            "Glatte, physikalisch begrenzte Schlägerbewegungen ohne Sprünge; der Agent nutzt die Schlägerneigung aktiv für druckvolle Schläge mit Spin.",
        ),
        (
            "4.3 Vermeidung von „Reward Hacking“",
            "RL-Agenten finden konsequent Schlupflöcher in der Belohnungsfunktion: Im Projekt zeigte sich dies durch potenzielle Grifftreffer, mehrfaches Nachführen des Balls, zu vorsichtiges Spielen (out_of_bounds) sowie Nachfolgen übers Netz.",
            "Unvollständig definierte Regeln und zu milde Strafen machen Regelverstöße lokal lohnender als einen sauberen Schlag.",
            "Einführung eines 0,1-Sekunden-Kontakt-Cooldowns (ein echter Schlag zählt nicht mehrfach), eigene Kontaktklasse für den Holzgriff (−1,0), strenge Strafe für jeden weiteren Blattkontakt (−10,0), Entfernung von out_of_bounds sowie kontinuierliche Strafe für x < 0 (−1/30 pro Step).",
            "0 Doppeltreffer und 0 Grifftreffer über 100 Test-Seeds im finalen Modell; der Schläger verbleibt sauber auf der eigenen Tischhälfte.",
        ),
        (
            "4.4 Sample-Effizienz und Parallelisierung (PPO vs. SAC)",
            "PPO auf einem einzelnen CPU-Kern benötigte in Training 2 über 3 Millionen Steps und entsprechend lange Rechenzeit, um zuverlässig zu generalisieren.",
            "On-Policy-Verfahren wie PPO verwerfen gesammelte Erfahrungen nach jedem Update-Schritt, und ein einzelner Simulationsprozess nutzt moderne Mehrkern-CPUs kaum aus.",
            "Umstieg auf das Off-Policy-Verfahren SAC (buffer_size = 200.000) in Kombination mit SubprocVecEnv über 6 parallele CPU-Kerne (gradient_steps = 6) sowie synchrones Checkpointing von Modellgewichten und Replay Buffer.",
            "Erheblich höherer Simulationsdurchsatz und ~6× bessere Sample-Effizienz: 90 % Trefferquote bereits nach 450k Steps statt ~2,5M–3,0M Steps.",
        ),
        (
            "4.5 Fluch der Dimensionalität (13D- vs. 7D-Aktionsraum)",
            "In Training 3 erreichte SAC trotz höherer Sample-Effizienz bis 480k Steps keinerlei Plattentreffer (0 %) und zeigte stark unruhiges Explorationsverhalten.",
            "Die gleichzeitige Ausweitung von 3D auf 13D vergrößerte das Explorationsvolumen drastisch. Zusätzliche Ziel- und Winkelgeschwindigkeiten waren zudem bei 30 Hz Aktionsfrequenz gegenüber dem PD-Regler redundant.",
            "Gezielte Reduktion des Aktionsraums auf 7D (Zielposition + Quaternion) sowie Entfernung der Schläger-Winkelgeschwindigkeit aus der Observation (19D).",
            "Durchbruch in Training 4: ruhige, zielgerichtete Schlägerführung und 100 % Trefferquote beim Checkpoint 1.065.000 Steps.",
        ),
        (
            "4.6 Entkopplung von Aktionsfrequenz und Rendering",
            "Das Erzeugen von Videos (60 FPS) oder das Drosseln auf Echtzeit (human) darf weder die Trainingsfrequenz (30 Hz) verlangsamen noch die Physik beeinflussen.",
            "Eine direkte Kopplung von Render-Rate und env.step()-Takt würde bei 30 Hz nur ruckelige Videos liefern oder den Trainingsdurchsatz massiv bremsen.",
            'Trennung der Raten in TableTennisEnv und mujocoSimulation: Im Trainingsmodus (render_mode=None) erfolgt keinerlei Rendering; für "video" werden Frames nur bei Erreichen des nächsten 1/60-s-Zeitpunkts aufgenommen, für "human" per perf_counter synchronisiert.',
            "Voller Trainingsdurchsatz ohne Grafik-Overhead sowie reproduzierbare 60-FPS-Videos mit identischem Reward-Verlauf wie im Trainingsmodus.",
        ),
    ]

    for title, problem, cause, solution, result in challenges:
        add_h2(doc, title)
        add_rich_bullet(doc, "Problem: ", problem, space_after=1.6)
        add_rich_bullet(doc, "Ursache: ", cause, space_after=1.6)
        add_rich_bullet(doc, "Lösung: ", solution, space_after=1.6)
        add_rich_bullet(doc, "Ergebnis: ", result, space_after=3.5)

    # -----------------------------------------------------------------------
    # 5. Fazit und Ausblick
    # -----------------------------------------------------------------------
    add_h1(doc, "5. Fazit und Ausblick")

    add_h2(doc, "5.1 Zusammenfassung der Ergebnisse")
    add_body(
        doc,
        "Das Projektziel wurde vollständig erreicht: Mit Table Tennis RL steht eine physikalisch kalibrierte, modular aufgebaute 3D-MuJoCo-Umgebung für Gymnasium zur Verfügung, in der ein autonomer SAC-Agent einen Tischtennisball aus zufälligen Startpositionen zu 100 % regelkonform (100/100 Test-Seeds, 0 Doppel- und 0 Grifftreffer) über das Netz auf die gegnerische Tischhälfte schlägt. Mit einer mittleren Aufprallgeschwindigkeit von 11,86 m/s und 102,4 rad/s Ballrotation nutzt das finale Modell die 6-DoF-Schlägerführung aktiv für dynamische Schläge und bleibt dabei sauber auf der eigenen Hälfte.",
    )
    add_body(
        doc,
        "Besonders wertvoll war das systematische, iterative Vorgehen: Erst die Kombination aus präziser Physikkalibrierung, strengem Reward-Design gegen Reward Hacking, dem Wechsel auf parallelisiertes SAC sowie der bewussten Reduktion des Aktionsraums auf die wesentlichen 7 Freiheitsgrade führte zum Durchbruch.",
    )

    add_h2(doc, "5.2 Mögliche Erweiterungen")
    add_rich_bullet(
        doc,
        "Ankommende Bälle mit Startgeschwindigkeit und Spin: ",
        "Erweiterung von reset() um realistische Ballflugbahnen statt reinem Fallenlassen (die entsprechende Schnittstelle ist in set_ball_state bereits vorbereitet).",
    )
    add_rich_bullet(
        doc,
        "Gezielte Ballplatzierung: ",
        "Aufnahme einer variablen Zielzone auf der gegnerischen Tischhälfte in Observation und Reward, um präzise Ecken- oder Linienschläge zu trainieren.",
    )
    add_rich_bullet(
        doc,
        "Feinjustierung von Spin und Schlagästhetik: ",
        "Behutsame Erhöhung des Spin-Bonus, verbunden mit der Kontrolle, ob die Schlägerbewegung realistisch und spielnah bleibt.",
    )
    add_rich_bullet(
        doc,
        "Self-Play und Gegner-Agent: ",
        "Einführung eines zweiten Schlägers auf der gegenüberliegenden Tischseite für vollständige Ballwechsel.",
    )

    # -----------------------------------------------------------------------
    # 6. Verwendung von KI als Hilfsmittel (identisch zu README.md)
    # -----------------------------------------------------------------------
    add_h1(doc, "6. Verwendung von KI als Hilfsmittel")
    add_body(
        doc,
        "Im Rahmen dieses Projekts wurde Künstliche Intelligenz an geeigneten Stellen als Hilfsmittel eingesetzt. Zur Ideenfindung, Analyse, Konzeption, Problemdiagnose sowie zur Erstellung der Dokumentation kamen Large-Language-Model-Chatfenster (unter anderem Google Gemini, OpenAI ChatGPT und Anthropic Claude) sowie agentische Entwicklungswerkzeuge (unter anderem GitHub Copilot und Google Antigravity) zum Einsatz. Auf eine unkritische Übernahme von generiertem Code oder Dokumentationstexten wurde dabei konsequent verzichtet: Alle übernommenen Ergebnisse wurden zuvor vollständig nachvollzogen.",
    )
    p_exc = doc.add_paragraph()
    p_exc.paragraph_format.space_before = Pt(3)
    p_exc.paragraph_format.space_after = Pt(2)
    r_exc = p_exc.add_run("Einzige Ausnahme:")
    set_run_font(r_exc, size_pt=9.6, bold=True, color=NAVY)
    add_rich_bullet(
        doc,
        "",
        "Bei der Konfiguration der Rotationsphysik und des PD-Reglers wurde der entsprechende Code zwar ausführlich Zeile für Zeile dokumentiert und bestmöglich nachvollzogen; ein vertieftes fachliches Verständnis von Quaternionen sowie der Auslegung von Reglersystemen für eine abschließende kritische Einordnung fehlt jedoch und hätte den Rahmen dieses Projekts deutlich überschritten.",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_PATH)
    print(f"Dokument gespeichert: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_document()
