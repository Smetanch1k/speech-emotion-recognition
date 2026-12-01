"""Low-level python-docx helpers implementing the university formatting rules."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

TITLE_KZ = "Адамның дауысындағы эмоцияларды нейрондық желілер арқылы анықтау"
AUTHOR = "Қабыл Нұрдәулет Бакенұлы"


def set_run_font(run, name: str = "Times New Roman", size: int | None = 14,
                 bold: bool | None = None, italic: bool | None = None) -> None:
    run.font.name = name
    run.font.size = Pt(size) if size else None
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)


def style_document(doc: Document) -> None:
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(14)
    st.font.color.rgb = RGBColor(0, 0, 0)
    rpr = st.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), "Times New Roman")
    pf = st.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = Cm(1.25)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size, bold in (("Heading 1", 14, True), ("Heading 2", 14, True), ("Heading 3", 14, True)):
        h = doc.styles[name]
        h.font.name = "Times New Roman"
        h.font.size = Pt(size)
        h.font.bold = bold
        h.font.color.rgb = RGBColor(0, 0, 0)
        h.font.italic = False
        hrpr = h.element.get_or_add_rPr()
        hrfonts = hrpr.find(qn("w:rFonts"))
        if hrfonts is None:
            hrfonts = OxmlElement("w:rFonts")
            hrpr.append(hrfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            hrfonts.set(qn(attr), "Times New Roman")
        h.paragraph_format.space_before = Pt(6)
        h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.first_line_indent = Cm(0)

    for name in ("TOC 1", "TOC 2"):
        try:
            toc = doc.styles[name]
        except KeyError:
            continue
        toc.font.name = "Times New Roman"
        toc.font.size = Pt(14)


def page_setup(section) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(1.0)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.footer_distance = Cm(1.0)


def _field(paragraph, instr: str, placeholder: str = "1") -> None:
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text_el = OxmlElement("w:t")
    text_el.text = placeholder
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr_el)
    run._r.append(fld_sep)
    run._r.append(text_el)
    run._r.append(fld_end)
    set_run_font(run, size=12)


def add_page_number_footer(section) -> None:
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    _field(p, " PAGE ")


def add_toc(doc: Document) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-2" \\h \\z \\u '
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "Мазмұнды жаңарту үшін F9 пернесін басыңыз."
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    for el in (fld_begin, instr, fld_sep, placeholder, fld_end):
        run._r.append(el)


class Report:
    def __init__(self) -> None:
        self.doc = Document()
        style_document(self.doc)
        props = self.doc.core_properties
        props.title = TITLE_KZ
        props.subject = "Курстық жұмыс – дауыстағы эмоцияны тану"
        props.author = AUTHOR
        props.last_modified_by = AUTHOR
        props.keywords = "RAVDESS, CNN, BiLSTM, speech emotion recognition"
        props.language = "kk-KZ"
        self.headings: list[str] = []
        page_setup(self.doc.sections[0])
        self._first_section = self.doc.sections[0]

    # ---------------------------------------------------------------- text
    def p(self, text: str = "", *, indent: bool = True, bold: bool = False,
          italic: bool = False, align: str = "justify", size: int = 14,
          space_after: int = 0, space_before: int = 0):
        par = self.doc.add_paragraph()
        pf = par.paragraph_format
        pf.first_line_indent = Cm(1.25) if indent else Cm(0)
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.space_before = Pt(space_before)
        pf.space_after = Pt(space_after)
        pf.alignment = {
            "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
            "center": WD_ALIGN_PARAGRAPH.CENTER,
            "left": WD_ALIGN_PARAGRAPH.LEFT,
            "right": WD_ALIGN_PARAGRAPH.RIGHT,
        }[align]
        run = par.add_run(text)
        set_run_font(run, size=size, bold=bold, italic=italic)
        return par

    def h1(self, text: str, page_break: bool = True) -> None:
        par = self.doc.add_heading(text.upper(), level=1)
        pf = par.paragraph_format
        pf.page_break_before = page_break
        pf.first_line_indent = Cm(0)
        pf.space_before = Pt(0)
        pf.space_after = Pt(12)
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        for run in par.runs:
            set_run_font(run, size=14, bold=True)
        self.headings.append(text.upper())

    def h2(self, text: str) -> None:
        par = self.doc.add_heading(text, level=2)
        pf = par.paragraph_format
        pf.first_line_indent = Cm(1.25)
        pf.space_before = Pt(10)
        pf.space_after = Pt(6)
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in par.runs:
            set_run_font(run, size=14, bold=True)
        self.headings.append(text)

    def bullets(self, items: list[str], dash: str = "– ") -> None:
        for item in items:
            self.p(dash + item)

    def formula(self, text: str, number: str) -> None:
        par = self.doc.add_paragraph()
        pf = par.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Pt(6)
        pf.space_after = Pt(6)
        run = par.add_run(text)
        set_run_font(run, size=14, italic=False)
        # right-aligned number via tab stops
        pf.right_indent = Cm(0)
        run2 = par.add_run("\t(" + number + ")")
        set_run_font(run2, size=14)
        tabs = pf.tab_stops
        tabs.add_tab_stop(Cm(17.0), alignment=2)

    def page_break(self) -> None:
        self.doc.add_page_break()

    def new_section(self) -> None:
        section = self.doc.add_section(WD_SECTION.NEW_PAGE)
        page_setup(section)
        return section

    # ---------------------------------------------------------------- objects
    def table(self, caption: str, headers: list[str], rows: list[list[str]],
              widths: list[float] | None = None, font: int = 11,
              align_first_left: bool = True, note: str | None = None) -> None:
        self.p(caption, indent=False, size=12, align="left", space_before=6, space_after=3)
        table = self.doc.add_table(rows=1, cols=len(headers))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True
        hdr = table.rows[0].cells
        for i, h in enumerate(headers):
            hdr[i].text = ""
            par = hdr[i].paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.first_line_indent = Cm(0)
            par.paragraph_format.space_before = Pt(1)
            par.paragraph_format.space_after = Pt(1)
            run = par.add_run(str(h))
            set_run_font(run, size=font, bold=True)
        tr_pr = table.rows[0]._tr.get_or_add_trPr()
        tbl_header = OxmlElement("w:tblHeader")
        tbl_header.set(qn("w:val"), "true")
        tr_pr.append(tbl_header)
        for row in rows:
            cells = table.add_row().cells
            for i, value in enumerate(row):
                cells[i].text = ""
                par = cells[i].paragraphs[0]
                par.paragraph_format.first_line_indent = Cm(0)
                par.paragraph_format.space_before = Pt(1)
                par.paragraph_format.space_after = Pt(1)
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and align_first_left) else WD_ALIGN_PARAGRAPH.CENTER
                run = par.add_run(str(value))
                set_run_font(run, size=font)
        if widths:
            for row in table.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        if note:
            self.p(note, indent=False, size=11, align="left", space_before=2, space_after=6)
        else:
            self.p("", indent=False, size=6, space_after=2)

    def figure(self, path: Path | str, caption: str, width_cm: float = 15.5) -> None:
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.first_line_indent = Cm(0)
        par.paragraph_format.space_before = Pt(6)
        par.paragraph_format.space_after = Pt(3)
        par.add_run().add_picture(str(path), width=Cm(width_cm))
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.first_line_indent = Cm(0)
        cap.paragraph_format.space_after = Pt(8)
        run = cap.add_run(caption)
        set_run_font(run, size=12)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(path)
