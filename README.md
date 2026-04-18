# Spatial audio

Take a stereo song, describe where you want each instrument to sit in 3D, and get
back a binaural mix for headphones.

**Pipeline:** Demucs splits the track into 4 stems (vocals / drums / bass / other)
→ Claude turns your prompt into per-stem 3D positions → each mono stem is
spatialized (ITD + ILD + head-shadow + front/back cue + distance attenuation)
and summed to a stereo output.

## Setup

```bash
cd /Users/shailesh/learning_code/audio-app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env: set ANTHROPIC_API_KEY=sk-ant-...
```

First run will download the htdemucs model (~80 MB) to `~/.cache/torch/hub/`.

## Run

```bash
uvicorn backend.main:app --reload
```

Open http://localhost:8000.

1. Upload a wav/mp3 (short clips, ~30s, iterate faster than full songs).
2. Describe the spatial layout in plain English, e.g.
   - *"vocals in front of me, drums far behind, bass close and centered,
     guitar floating slightly above to the left"*
   - *"everything swirling around my head, vocals closest"*
3. Click Render. Wait 30s–2min depending on clip length and CPU/GPU.
4. Put on **headphones** (this is binaural — it won't sound right on speakers).

## Architecture

```
audio-app/
├── backend/
│   ├── main.py         FastAPI /process endpoint
│   ├── separate.py     Demucs wrapper → 4 mono stems
│   ├── position.py     Claude tool-use → validated Position dict
│   ├── spatialize.py   binaural renderer (ITD/ILD/head-shadow)
│   └── schemas.py      pydantic Position model
├── frontend/
│   ├── index.html
│   └── app.js
├── uploads/            user uploads (gitignored)
├── outputs/            rendered wavs (gitignored)
└── requirements.txt
```

## On the spatialization method

Instead of convolving each stem with measured HRIRs from a SOFA dataset, this
uses a lightweight, self-contained approximation:

- **ITD** (interaural time difference): up to ±0.66 ms delay on the far ear.
- **ILD** (interaural level difference): equal-power pan scaled by cos(elevation).
- **Head shadow**: low-pass the far ear when source is off-axis.
- **Front/back cue**: attenuate highs for sources behind (weakest cue overall).
- **Elevation cue**: subtle high-frequency tilt.
- **Distance**: 1/d amplitude attenuation.

This won't match a per-subject HRTF, but on headphones you'll clearly hear
left/right and near/far. Front/back is harder without proper HRIRs — if the
effect feels weak there, swap `spatialize.py` for a SOFA-based HRIR convolution
using e.g. `spaudiopy` or `sofar`.

## Coordinate convention

| | |
|---|---|
| azimuth | 0 = front, +90 = right, 180 = behind, -90 = left |
| elevation | 0 = ear level, +90 = overhead, min -40 |
| distance | meters, 0.5 (in-head) to 10 (far) |

## Out of scope for v1

- Animated / moving sources (positions are static)
- Room reverb
- 6-stem separation (change `model="htdemucs"` → `"htdemucs_6s"` in separate.py)
- Dolby Atmos / ADM BWF export
