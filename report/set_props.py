"""Set document core properties that Word may overwrite on save.

    python -m report.set_props report/Курстық_жұмыс_Қабыл_Нұрдәулет.docx
"""
from __future__ import annotations

import sys
from pathlib import Path

from docx import Document

TITLE = "Адамның дауысындағы эмоцияларды нейрондық желілер арқылы анықтау"
AUTHOR = "Қабыл Нұрдәулет Бакенұлы"


def main(paths: list[str]) -> None:
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            print("skip (missing):", path)
            continue
        doc = Document(str(path))
        props = doc.core_properties
        props.title = TITLE
        props.subject = "Курстық жұмыс – дауыстағы эмоцияны тану"
        props.author = AUTHOR
        props.last_modified_by = AUTHOR
        props.keywords = "RAVDESS, CNN, BiLSTM, speech emotion recognition"
        props.language = "kk-KZ"
        doc.save(str(path))
        print("properties updated:", path.name)


if __name__ == "__main__":
    main(sys.argv[1:])
