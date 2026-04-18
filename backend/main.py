"""FastAPI app: upload audio + prompt, return binaural-rendered wav."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

import soundfile as sf
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .position import positions_from_prompt
from .separate import separate
from .spatialize import mix_stems

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("audio-app")

ROOT = Path(__file__).resolve().parent.parent
UPLOADS = ROOT / "uploads"
OUTPUTS = ROOT / "outputs"
FRONTEND = ROOT / "frontend"
UPLOADS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

app = FastAPI(title="Spatial audio")


@app.post("/process")
async def process(audio: UploadFile = File(...), prompt: str = Form(...)):
    job_id = uuid.uuid4().hex[:10]
    suffix = Path(audio.filename or "input.wav").suffix or ".wav"
    in_path = UPLOADS / f"{job_id}{suffix}"
    out_path = OUTPUTS / f"{job_id}.wav"

    with in_path.open("wb") as f:
        f.write(await audio.read())
    log.info("[%s] received %s (%d bytes), prompt=%r", job_id, audio.filename, in_path.stat().st_size, prompt)

    try:
        log.info("[%s] separating stems…", job_id)
        stems, sr = separate(in_path)

        log.info("[%s] asking Claude for positions…", job_id)
        positions = positions_from_prompt(prompt).as_dict()
        log.info("[%s] positions: %s", job_id, {k: v.model_dump() for k, v in positions.items()})

        log.info("[%s] rendering binaural mix…", job_id)
        stereo = mix_stems(stems, sr, positions)

        sf.write(out_path, stereo, sr, subtype="PCM_16")
        log.info("[%s] wrote %s", job_id, out_path)
    except Exception as e:
        log.exception("[%s] failed", job_id)
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "job_id": job_id,
        "output_url": f"/outputs/{out_path.name}",
        "positions": {k: v.model_dump() for k, v in positions.items()},
    }


app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
