"""Turn a free-text prompt into per-stem spatial positions via OpenRouter."""

from __future__ import annotations

import json
import os

import httpx

from .schemas import STEM_NAMES, StemPositions

MODEL = "anthropic/claude-haiku-4-5"

SYSTEM_PROMPT = """You place musical stems in 3D space for binaural rendering.

You receive a user description of how a song should feel spatially. Return a
JSON object with positions for each of the four stems: vocals, drums, bass, other.

Coordinate convention:
- azimuth (degrees): 0 = directly in front, +90 = right, 180 = behind, -90 = left.
- elevation (degrees): 0 = ear level, +90 = overhead, negative = below (min -40).
- distance (meters): 0.5 = very close, 1.5 = normal, 3-10 = far.

Guidelines:
- If the user says nothing specific about a stem, keep it near the front (azimuth
  in [-30, 30], elevation 0, distance ~1.5). Bass usually benefits from being
  close and centered (azimuth 0, distance 1.0).
- Do not put everything in the exact same spot: a slight spread sounds more 3D.
- Interpret casual phrases: "in your head" = distance 0.5; "far away" = distance >= 5;
  "behind me" = azimuth 180; "above" = elevation 45-70.

Respond with ONLY a JSON object in this exact format, no other text:
{
  "vocals":  {"azimuth": 0,   "elevation": 0, "distance": 1.5},
  "drums":   {"azimuth": -15, "elevation": 0, "distance": 1.8},
  "bass":    {"azimuth": 0,   "elevation": 0, "distance": 1.0},
  "other":   {"azimuth": 20,  "elevation": 0, "distance": 1.8}
}"""


def positions_from_prompt(prompt: str) -> StemPositions:
    """Call a model via OpenRouter and return validated stem positions."""
    api_key = os.environ["ANTHROPIC_API_KEY"]

    response = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 512,
            "temperature": 0,
        },
        timeout=30,
    )
    response.raise_for_status()

    text = response.json()["choices"][0]["message"]["content"].strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    data = json.loads(text)
    return StemPositions(**data)
