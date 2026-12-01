"""Build the defence presentation (11 slides, PPTX)."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

from src import config as C  # noqa: E402
from src.analyze import load_results  # noqa: E402

RES = load_results()
OUT = ROOT / "report" / "Презентация_Қабыл_Нұрдәулет.pptx"

NAVY = RGBColor(0x14, 0x2A, 0x4C)
ACCENT = RGBColor(0x1F, 0x6F, 0xC4)
GREY = RGBColor(0x55, 0x5F, 0x6D)
LIGHT = RGBColor(0xEC, 0xF3, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def n(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def vals(prefix, key):
    return [RES[k]["metrics"][key] for k in RES if k.startswith(prefix)]


def pm(prefix, key, d=3):
    v = vals(prefix, key)
    if len(v) == 1:
        return n(v[0], d)
    return f"{n(statistics.mean(v), d)} ± {n(statistics.stdev(v), d)}"


def add_text(slide, left, top, width, height, text, size=16, bold=False, color=NAVY,
             align=PP_ALIGN.LEFT, font="Times New Roman", spacing=1.0):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = font
    return box


def slide_base(prs, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bg.fill.solid()
    bg.fill.fore_color.rgb = ACCENT
    bg.line.fill.background()
    add_text(slide, 0.55, 0.35, 12.3, 0.7, title, size=28, bold=True)
    line = slide.shapes.add_shape(1, Inches(0.55), Inches(1.05), Inches(12.2), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = LIGHT
    line.line.fill.background()
    return slide


def bullets(slide, items, left=0.75, top=1.35, width=11.9, height=4.9, size=17):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        p.line_spacing = 1.1
        run = p.add_run()
        run.text = "•  " + item
        run.font.size = Pt(size)
        run.font.name = "Times New Roman"
        run.font.color.rgb = NAVY
    return box


def add_table(slide, headers, rows, left, top, width, height, col_widths=None, size=12):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    table = shape.table
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            for r in p.runs:
                r.font.size = Pt(size)
                r.font.bold = True
                r.font.name = "Times New Roman"
                r.font.color.rgb = WHITE
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
    for i, row in enumerate(rows, 1):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(value)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.name = "Times New Roman"
                    r.font.color.rgb = NAVY
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
    if col_widths:
        for j, w in enumerate(col_widths):
            table.columns[j].width = Inches(w)
    return table


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    props = prs.core_properties
    props.title = ("Адамның дауысындағы эмоцияларды нейрондық желілер арқылы анықтау "
                   "– қорғауға арналған презентация")
    props.author = "Қабыл Нұрдәулет Бакенұлы"
    props.last_modified_by = "Қабыл Нұрдәулет Бакенұлы"
    props.subject = "Курстық жұмыс"
    props.keywords = "RAVDESS, CNN, BiLSTM, speech emotion recognition"

    # 1 ---------- title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    band = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(2.3))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()
    add_text(s, 0.8, 0.55, 11.7, 0.5, "«Л.Н. Гумилев атындағы Еуразия ұлттық университеті» КеАҚ",
             size=15, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 0.8, 1.05, 11.7, 0.6, "Жасанды интеллект технологиялары кафедрасы",
             size=15, color=WHITE, align=PP_ALIGN.CENTER)
    add_text(s, 0.7, 2.8, 11.9, 1.4,
             "Адамның дауысындағы эмоцияларды\nнейрондық желілер арқылы анықтау",
             size=36, bold=True, align=PP_ALIGN.CENTER)
    add_text(s, 0.8, 4.5, 11.7, 1.5,
             "Курстық жұмыс қорғауы\n\nОрындаған: Қабыл Нұрдәулет Бакенұлы, ЖИТ-33\n"
             "Ғылыми жетекші: ________________________",
             size=16, align=PP_ALIGN.CENTER, color=GREY)
    add_text(s, 0.8, 6.6, 11.7, 0.4, "Астана, 2026", size=14, align=PP_ALIGN.CENTER, color=GREY)

    # 2 ---------- relevance
    s = slide_base(prs, "Өзектілік, мәселе және мақсат")
    bullets(s, [
        "Дауыс – эмоцияны жеткізетін негізгі арна; дауыстық көмекшілер, call-орталықтар, "
        "қашықтықтан мониторинг үшін автоматты тану қажет.",
        "Мәселе: бір эмоция әр дикторда әртүрлі; «бейтарап–тыныш», «мұң–тыныш» "
        "акустикалық жағынан жақын; деректер шағын және актерлік.",
        "Мақсат: RAVDESS негізінде сегіз эмоцияны дикторға тәуелсіз анықтайтын терең оқыту "
        "моделін әзірлеу және базалық әдіспен салыстыру.",
        "Міндеттер: деректерді талдау → лог-мел белгілері → CNN/CRNN → 3 тұқыммен эксперимент "
        "→ қателерді талдау → прототип.",
        "Жаңалығы: дикторға тәуелсіз бөлу, аугментация абляциясы және толық қайталанатын "
        "эксперимент журналы.",
    ], size=16)

    # 3 ---------- data
    s = slide_base(prs, "Деректер жиыны: RAVDESS")
    dur = json.loads((ROOT / "data" / "duration_stats.json").read_text(encoding="utf-8"))
    s.shapes.add_picture(str(C.FIGURE_DIR / "fig_dataset.png"), Inches(5.45), Inches(1.35),
                         width=Inches(7.5))
    bullets(s, [
        "1440 аудиожазба, 24 актер (12 әйел, 12 еркек)",
        "8 эмоция: бейтарап, тыныш, қуаныш, мұң, ашу, қорқыныш, жиіркеніш, таңырқау",
        f"48 кГц, орташа ұзақтығы ≈ {n(dur['mean'], 1)} с",
        "Лицензия: CC BY-NC-SA 4.0",
        "Теңгерімсіздік: «бейтарап» – 96, қалғандары – 192 жазба",
    ], left=0.6, top=1.4, width=4.7, size=15)
    add_text(s, 0.6, 5.9, 6.0, 0.8,
             "Бөлу: 1–16 актер – оқыту (960),\n17–20 – валидация (240), 21–24 – тест (240)",
             size=15, bold=True, color=ACCENT)

    # 4 ---------- preprocessing
    s = slide_base(prs, "Алдын ала өңдеу және белгілер")
    s.shapes.add_picture(str(C.FIGURE_DIR / "fig_wave_mel.png"), Inches(5.6), Inches(1.4),
                         width=Inches(7.2))
    bullets(s, [
        "Моно, 22050 Гц-ке қайта үлгілеу",
        "3,0 с терезе: ортасынан қию / нөлмен толықтыру",
        "STFT: 2048 терезе, 512 қадам, 64 мел-арна",
        "64×130 лог-мел спектрограмма (дБ)",
        "Нормализация: тек оқыту жиынының μ және σ",
        "Аугментация: жылжыту, күшейту, SpecAugment, шу",
    ], left=0.6, top=1.4, width=4.8, size=15)

    # 5 ---------- architectures
    s = slide_base(prs, "Модель архитектуралары")
    s.shapes.add_picture(str(C.FIGURE_DIR / "fig_arch_cnn.png"), Inches(0.6), Inches(1.35),
                         width=Inches(12.1))
    s.shapes.add_picture(str(C.FIGURE_DIR / "fig_arch_crnn.png"), Inches(0.6), Inches(4.35),
                         width=Inches(12.1))
    add_text(s, 0.6, 6.85, 12.1, 0.4,
             "CNN – 155 352 параметр; CNN–BiLSTM – 732 889 параметр. Ортақ кіріс, ортақ оқыту режимі.",
             size=12, color=GREY)

    # 6 ---------- experiment setup
    s = slide_base(prs, "Эксперимент схемасы")
    add_table(s, ["Кезең", "Конфигурация", "Мақсаты"], [
        ["E00", "CNN, lr ∈ {2,5·10⁻⁴; 5·10⁻⁴; 10⁻³}, 15 эпоха", "LR іріктеу (валидация)"],
        ["E03", "CNN, аугментациясыз, 3 тұқым", "Абляция: аугментациясыз"],
        ["E04", "CNN, аугментациямен, 3 тұқым", "Негізгі CNN"],
        ["E05", "CNN–BiLSTM, аугментациямен, 3 тұқым", "Уақыттық модельдеу"],
        ["E06", "CNN, lr 10⁻³, 3 тұқым + ансамбль", "Жақсарту: қарқын, біріктіру"],
        ["E01–E02", "Majority, MFCC+SVM", "Базалық шешімдер"],
    ], 0.6, 1.35, 8.1, 3.2, col_widths=[1.3, 4.2, 2.6], size=13)
    bullets(s, [
        "AdamW, batch 64, 30 эпоха",
        "CE + label smoothing 0,05",
        "lr 5·10⁻⁴ → 10⁻³ (валидацияда қайта тексерілді)",
        "Early stopping: patience 8",
        "Seed 42/43/44, CPU (12 ядро)",
        "Тест – тек қорытынды бағалауға",
    ], left=8.95, top=1.35, width=4.0, size=13)
    add_text(s, 0.6, 4.5, 8.1, 1.9,
             "Әр жүгіріс үшін config.json, history.json, best.pt, predictions.csv және "
             "result.json автоматты сақталады. Барлық гиперпараметрлер валидация жиынында "
             "іріктеліп, тестке дейін бекітіледі.", size=15)

    # 7 ---------- results
    s = slide_base(prs, "Негізгі нәтижелер")
    rows = [
        ["Majority baseline", n(RES["baseline_majority"]["metrics"]["accuracy"]),
         n(RES["baseline_majority"]["metrics"]["macro_f1"]),
         n(RES["baseline_majority"]["metrics"]["uar"])],
        ["SVM (MFCC)", n(RES["baseline_svm_mfcc"]["metrics"]["accuracy"]),
         n(RES["baseline_svm_mfcc"]["metrics"]["macro_f1"]),
         n(RES["baseline_svm_mfcc"]["metrics"]["uar"])],
        ["CNN, аугментациясыз", pm("cnn_noaug_s", "accuracy"), pm("cnn_noaug_s", "macro_f1"),
         pm("cnn_noaug_s", "uar")],
        ["CNN, аугм., lr 5·10⁻⁴", pm("cnn_aug_s", "accuracy"), pm("cnn_aug_s", "macro_f1"),
         pm("cnn_aug_s", "uar")],
        ["CNN, аугм., lr 1·10⁻³", pm("cnn_aug1e3_s", "accuracy"),
         pm("cnn_aug1e3_s", "macro_f1"), pm("cnn_aug1e3_s", "uar")],
        ["CNN–BiLSTM, аугментациямен", pm("crnn_aug_s", "accuracy"), pm("crnn_aug_s", "macro_f1"),
         pm("crnn_aug_s", "uar")],
    ]
    if "ensemble_cnn_aug1e3" in RES:
        em = RES["ensemble_cnn_aug1e3"]["metrics"]
        rows.append(["CNN ансамблі (3 тұқым)", n(em["accuracy"]), n(em["macro_f1"]),
                     n(em["uar"])])
    add_table(s, ["Модель", "Accuracy", "Macro-F1", "UAR"], rows,
              0.6, 1.3, 8.3, 3.6, col_widths=[3.6, 1.6, 1.6, 1.5], size=12)
    svm_f1 = RES["baseline_svm_mfcc"]["metrics"]["macro_f1"]
    cnn_f1 = statistics.mean(vals("cnn_aug1e3_s", "macro_f1"))
    best_single = max(vals("cnn_aug1e3_s", "accuracy"))
    aug_delta = (statistics.mean(vals("cnn_aug_s", "accuracy"))
                 - statistics.mean(vals("cnn_noaug_s", "accuracy"))) * 100
    add_text(s, 0.6, 4.95, 8.3, 2.2,
             f"Ең үздік конфигурация – CNN, lr 1·10⁻³: орташа "
             f"{n(statistics.mean(vals('cnn_aug1e3_s', 'accuracy')) * 100, 1)} % (үздік жүгіріс "
             f"{n(best_single * 100, 1)} %), macro-F1 SVM-нен "
             f"+{n((cnn_f1 - svm_f1) * 100, 1)} п.т. артық. Аугментация "
             f"+{n(aug_delta, 1)} п.т. дәлдік беріп, тұқымға тәуелділікті азайтты. "
             f"CNN–BiLSTM шағын деректе артта қалды.", size=14)
    s.shapes.add_picture(str(C.FIGURE_DIR / "fig_per_class_f1.png"), Inches(9.05), Inches(1.6),
                         width=Inches(4.0))

    # 8 ---------- confusion
    s = slide_base(prs, "Қателерді талдау: шатасу матрицасы")
    s.shapes.add_picture(str(C.FIGURE_DIR / "fig_confusion_cnn.png"), Inches(0.5), Inches(1.3),
                         width=Inches(5.9))
    s.shapes.add_picture(str(C.FIGURE_DIR / "fig_confusion_crnn.png"), Inches(6.6), Inches(1.3),
                         width=Inches(5.9))
    add_text(s, 0.6, 6.15, 12.1, 1.0,
             "Негізгі шатасулар: «мұң → тыныш», «мұң → жиіркеніш», «бейтарап → тыныш». "
             "Қателердің орташа сенімділігі 0,47 (дұрыстарында 0,71) – калибрлеу қажет.",
             size=14, color=GREY)

    # 9 ---------- tsne / errors
    s = slide_base(prs, "Эмбеддингтер және қате мысалдар")
    s.shapes.add_picture(str(C.FIGURE_DIR / "fig_tsne.png"), Inches(0.5), Inches(1.3),
                         width=Inches(7.6))
    add_text(s, 8.3, 1.4, 4.5, 1.2,
             "t-SNE: сыныптар толық ажырамайды; CNN сәл тығызырақ (silhouette 0,061 / 0,054)",
             size=15, bold=True, color=ACCENT)
    s.shapes.add_picture(str(C.FIGURE_DIR / "fig_errors.png"), Inches(8.3), Inches(2.2),
                         width=Inches(4.5))
    add_text(s, 8.3, 5.7, 4.5, 1.2,
             "Әлсіз қарқындылық, қысқа жазбалар және актер мәнері – негізгі себептер.",
             size=13, color=GREY)

    # 10 ---------- prototype
    s = slide_base(prs, "Бағдарламалық прототип")
    bullets(s, [
        "CLI: python -m src.predict file.wav --topk 3",
        "FastAPI: POST /predict (WAV → JSON), демо-бет",
        "Модульдік код: data / model / train / baseline / analyze",
        "Барлық эксперимент қайталанады: seed, config, орта",
        "README + requirements.txt + tests",
    ], left=0.7, top=1.4, width=5.6, size=15)
    demo = (C.OUTPUT_DIR / "prototype_demo.txt")
    text = demo.read_text(encoding="utf-8") if demo.exists() else "CLI демонстрациясы"
    box = s.shapes.add_shape(1, Inches(6.5), Inches(1.45), Inches(6.2), Inches(3.0))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0x11, 0x18, 0x27)
    box.line.fill.background()
    add_text(s, 6.7, 1.6, 5.8, 2.7, text.strip(), size=11, color=RGBColor(0xE5, 0xE7, 0xEB),
             font="Consolas")
    add_text(s, 6.5, 4.7, 6.2, 1.2,
             "Прототип 8 сыныпты таниды, 3 с терезеге сүйенеді және өндірістік емес, "
             "зерттеу мақсатындағы демонстрация болып табылады.", size=14, color=GREY)

    # 11 ---------- conclusion
    s = slide_base(prs, "Қорытынды")
    bullets(s, [
        "Мақсат орындалды: дикторға тәуелсіз 8 сыныпты жіктеу; CNN дәлдігі "
        f"{n(statistics.mean(vals('cnn_aug1e3_s', 'accuracy')) * 100, 1)} % (үздік жүгіріс "
        f"{n(max(vals('cnn_aug1e3_s', 'accuracy')) * 100, 1)} %), ансамбль "
        f"{n(RES['ensemble_cnn_aug1e3']['metrics']['accuracy'] * 100, 1)} %.",
        "Аугментация тұрақтылықты арттырды, оқыту қарқынын толық бюджетте қайта тексеру "
        f"дәлдікті +{n((statistics.mean(vals('cnn_aug1e3_s', 'accuracy')) - statistics.mean(vals('cnn_aug_s', 'accuracy'))) * 100, 1)} п.т. көтерді; SVM едәуір артта қалды.",
        "Теріс нәтиже: CNN–BiLSTM шағын деректе 733 мың параметрмен асыра үйреніп, CNN-нен "
        "артта қалды.",
        "Шектеулер: актерлік ағылшын деректері, шағын тест жиыны (±6 п.т.), CPU-ға "
        "бейімделген модель.",
        "Даму: қазақ тіліндегі корпус, wav2vec 2.0, кросс-корпустық бағалау, калибрлеу, "
        "Grad-CAM.",
        "Этика: дауыс – биометриялық дерек; келісім және адамның қадағалауы қажет.",
    ], size=15)
    add_text(s, 0.7, 6.55, 11.9, 0.5, "Назарларыңызға рахмет!", size=20, bold=True,
             align=PP_ALIGN.CENTER, color=ACCENT)

    prs.save(OUT)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
