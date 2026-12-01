"""Minimal HTTP service for the trained model (FastAPI + Uvicorn).

Run:
    pip install fastapi python-multipart
    uvicorn src.app:app --reload --port 8000
Then open http://127.0.0.1:8000 (demo page) or POST /predict with a wav file.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse

from . import config as C
from .predict import predict_file

app = FastAPI(title="Speech Emotion Recognition API", version="1.0")

PAGE = """
<!doctype html><html lang="kk"><head><meta charset="utf-8">
<title>Дауыс эмоциясын анықтау</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;max-width:640px;margin:40px auto;color:#111}
h1{font-size:22px} .card{border:1px solid #ddd;border-radius:10px;padding:20px}
button{padding:8px 16px;border-radius:8px;border:1px solid #2563eb;background:#2563eb;color:#fff}
#out{margin-top:18px;font-size:15px;white-space:pre-line}
</style></head><body>
<div class="card">
<h1>Дауыс арқылы эмоцияны анықтау</h1>
<p>WAV файл жүктеңіз (16 кГц және одан жоғары, моно немесе стерео).</p>
<input type="file" id="f" accept="audio/*">
<button onclick="send()">Талдау</button>
<div id="out"></div>
</div>
<script>
async function send(){
  const f=document.getElementById('f').files[0];
  if(!f){document.getElementById('out').textContent='Файл таңдаңыз';return;}
  const fd=new FormData(); fd.append('file', f);
  document.getElementById('out').textContent='Өңделуде...';
  const r=await fetch('/predict',{method:'POST',body:fd});
  const j=await r.json();
  if(j.top){
    document.getElementById('out').textContent =
      'Болжам: '+j.prediction_kz+' ('+j.prediction+'), сенімділік '+(j.confidence*100).toFixed(1)+'%\\n'+
      j.top.map(t=>t.emotion_kz+': '+(t.probability*100).toFixed(1)+'%').join('\\n');
  } else { document.getElementById('out').textContent='Қате: '+JSON.stringify(j); }
}
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "emotions": C.EMOTION_EN}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        path = tmp.name
    try:
        return predict_file(path)
    finally:
        Path(path).unlink(missing_ok=True)
