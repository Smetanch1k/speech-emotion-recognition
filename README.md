# Дауыстағы эмоцияны тану (Speech Emotion Recognition)

Курстық жұмыс: **«Адамның дауысындағы эмоцияларды нейрондық желілер арқылы анықтау»**.
RAVDESS деректер жиынында сегіз эмоция сыныбын (бейтарап, тыныш, қуаныш, мұң, ашу,
қорқыныш, жиіркеніш, таңырқау) дикторға тәуелсіз анықтайтын терең оқыту модельдері.

Автор: Қабыл Нұрдәулет Бакенұлы, ЖИТ-33, 6В06112 – Жасанды интеллект технологиялары.

[![tests](https://github.com/Smetanch1k/speech-emotion-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/Smetanch1k/speech-emotion-recognition/actions/workflows/tests.yml)
[![docs](https://github.com/Smetanch1k/speech-emotion-recognition/actions/workflows/docs.yml/badge.svg)](https://github.com/Smetanch1k/speech-emotion-recognition/actions/workflows/docs.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Мазмұны

- лог-мел спектрограмма белгілері (64×130);
- базалық шешім: MFCC + SVM;
- CNN және CNN–BiLSTM архитектуралары;
- спектрограммалық аугментация (SpecAugment, жылжыту, шу);
- дикторға тәуелсіз train/val/test бөлу;
- эксперименттерді автоматты тіркеу, графиктер, қателерді талдау;
- CLI және FastAPI прототипі.

## Орнату

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Деректерді алу

```bash
python -m src.download          # RAVDESS (~200 МБ) жүктеу және ашу
```

Деректер `data/ravdess/` қалтасына шығады. Лицензия: CC BY-NC-SA 4.0
(тек коммерциялық емес академиялық пайдалану).

## Белгілерді дайындау

```bash
python -c "from src.data import compute_features; compute_features()"
```

Бірінші орындалуда лог-мел спектрограммалар `data/features_logmel.npz` файлына
кэштеледі (шамамен 1–2 минут).

## Базалық шешім

```bash
python -m src.baseline          # majority + MFCC/SVM
```

## Оқыту

```bash
python -m src.train --model cnn  --seed 42 --epochs 30 --aug --width 16 --lr 0.001 --name cnn_aug1e3_s42
python -m src.train --model crnn --seed 42 --epochs 30 --aug --width 16 --name crnn_aug_s42
```

Барлық эксперименттерді ретімен жүргізу:

```bash
python -m src.run_all
```

Үш тұқымның ықтималдықтарын біріктіру (ансамбль):

```bash
python -m src.ensemble --runs cnn_aug1e3_s42 cnn_aug1e3_s43 cnn_aug1e3_s44 --name ensemble_cnn_aug1e3
```

Нәтижелер `outputs/runs/<атауы>/` ішінде: `config.json`, `history.json`, `best.pt`,
`predictions.csv`, `result.json`, графиктер.

## Бағалау және визуализация

```bash
python -m src.analyze --stage all
```

Суреттер `outputs/figures/`, кестелер `outputs/tables/` қалтасына сақталады.

## Болжау (прототип)

```bash
python -m src.predict path/to/audio.wav --model cnn --topk 3
```

HTTP сервисі:

```bash
pip install fastapi python-multipart uvicorn
uvicorn src.app:app --port 8000
```

Ашылған бетте WAV файлды жүктеп, болжамды көруге болады. API: `POST /predict`.

## Жоба құрылымы

```
├── README.md
├── requirements.txt
├── configs/default.yaml
├── data/                  # шикі деректер және кэш
├── src/
│   ├── config.py          # константалар және бөлу
│   ├── download.py        # RAVDESS жүктеу
│   ├── data.py            # манифест, лог-мел, Dataset
│   ├── model.py           # CNN, CRNN
│   ├── train.py           # оқыту/тестілеу
│   ├── baseline.py        # majority, MFCC+SVM
│   ├── run_all.py         # эксперименттер жиынтығы
│   ├── ensemble.py        # ықтималдықтарды біріктіру
│   ├── analyze.py         # графиктер, t-SNE, қателер
│   ├── predict.py         # CLI прототипі
│   └── app.py             # FastAPI сервисі
├── tests/
├── outputs/               # runs/, figures/, tables/
└── models/                # дайын салмақтар
```

## Негізгі нәтижелер

Метрикалар нақты жүгірістерден алынған (`outputs/tables/experiments.csv`):

| Модель | Accuracy | Macro-F1 | UAR |
|---|---|---|---|
| Majority baseline | 0,133 | 0,029 | 0,125 |
| SVM (MFCC) | 0,408 | 0,392 | 0,395 |
| CNN, аугментациясыз (3 тұқым) | 0,515 ± 0,028 | 0,467 ± 0,054 | 0,488 ± 0,031 |
| CNN + аугментация, lr 5·10⁻⁴ (3 тұқым) | 0,543 ± 0,016 | 0,451 ± 0,023 | 0,509 ± 0,015 |
| CNN + аугментация, lr 10⁻³ (3 тұқым) | 0,560 ± 0,021 | 0,470 ± 0,014 | 0,525 ± 0,020 |
| CNN ансамблі (3 тұқым) | 0,575 | 0,480 | 0,539 |
| CNN–BiLSTM + аугментация (3 тұқым) | 0,408 ± 0,066 | 0,349 ± 0,075 | 0,384 ± 0,064 |

Барлық сандар `outputs/tables/experiments.csv` және `outputs/runs/*/result.json` файлдарынан
алынған; бөлу – дикторға тәуелсіз (тест актерлері 21–24).

## Қайталану

Барлық жүгірістерде кездейсоқтық тұқымы (42/43/44), орта және кітапхана нұсқалары
тіркеледі. Тест жиыны гиперпараметрлерді таңдауға пайдаланылмайды.

`data/manifest.csv` және әр жүгірістің `predictions.csv` файлдарындағы жолдар жоба
түбіріне қатысты салыстырмалы түрде сақталады (`data/ravdess/Actor_01/...`), сондықтан
репозиторийді кез келген қалтаға клондап, пәрмендерді сол жерден орындауға болады.

## Лицензия және дереккөздер

Код және осы репозиторийдегі құжаттар **MIT** лицензиясымен таратылады — `LICENSE` файлын
қараңыз. RAVDESS деректері репозиторийге қосылмаған: оның лицензиясы **CC BY-NC-SA 4.0**
(Livingstone S.R., Russo F.A. PLoS ONE 13(5): e0196391, 2018) және ол
`python -m src.download` пәрменімен жүктеледі.

## Автоматты тексеру (CI)

GitHub Actions екі жұмыс ағынын іске қосады:

- `tests.yml` — тәуелділіктерді орнатып, байт-компиляцияны, модульдік тесттерді және
  `outputs/runs/*/result.json` файлдарының толықтығын тексереді;
- `docs.yml` — `report.build_report` және `report.build_presentation` арқылы DOCX/PPTX
  қайта жинап, оларды артефакт ретінде жүктейді.

Толық PDF нұсқасын (Word өрістерін жаңарту және экспорт) `report/finalize.ps1` скрипті
жергілікті компьютерде, Microsoft Word орнатылған ортада жасайды.

## Дәйексөз (Citation)

Егер осы жұмысты пайдалансаңыз, `CITATION.cff` файлындағы үлгі бойынша сілтеме жасаңыз:

```bibtex
@software{kabyl2026ser,
  author  = {Қабыл, Нұрдәулет Бакенұлы},
  title   = {Адамның дауысындағы эмоцияларды нейрондық желілер арқылы анықтау},
  year    = {2026},
  version = {1.0.0},
  license = {MIT},
  url     = {https://github.com/Smetanch1k/speech-emotion-recognition}
}
```
