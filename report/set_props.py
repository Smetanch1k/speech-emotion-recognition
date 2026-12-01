"""Restore document properties that Word may overwrite on save/export.

    python -m report.set_props report/Курстық_жұмыс_Қабыл_Нұрдәулет.docx report/...pdf

Handles .docx (python-docx) and .pdf (pypdf); other files are skipped.
"""
from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from pypdf import PdfReader, PdfWriter

TITLE = "Адамның дауысындағы эмоцияларды нейрондық желілер арқылы анықтау"
AUTHOR = "Қабыл Нұрдәулет Бакенұлы"
SUBJECT = "Курстық жұмыс – дауыстағы эмоцияны тану"
KEYWORDS = "RAVDESS, CNN, BiLSTM, speech emotion recognition"


def update_docx(path: Path) -> None:
    doc = Document(str(path))
    props = doc.core_properties
    props.title = TITLE
    props.subject = SUBJECT
    props.author = AUTHOR
    props.last_modified_by = AUTHOR
    props.keywords = KEYWORDS
    props.language = "kk-KZ"
    doc.save(str(path))


def update_pdf(path: Path) -> None:
    reader = PdfReader(str(path))
    writer = PdfWriter(clone_from=reader)
    writer.add_metadata({
        "/Title": TITLE,
        "/Author": AUTHOR,
        "/Subject": SUBJECT,
        "/Keywords": KEYWORDS,
    })
    tmp = path.with_suffix(".pdf.tmp")
    with open(tmp, "wb") as fh:
        writer.write(fh)
    tmp.replace(path)


def main(paths: list[str]) -> None:
    failed = False
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            print("skip (missing):", path.name)
            continue
        try:
            if path.suffix.lower() == ".docx":
                update_docx(path)
            elif path.suffix.lower() == ".pdf":
                update_pdf(path)
            else:
                print("skip (unsupported):", path.name)
                continue
        except PermissionError:
            print("locked:", path.name)
            failed = True
            continue
        print("properties updated:", path.name)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
