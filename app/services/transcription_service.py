from __future__ import annotations

import re

import httpx
from fastapi import HTTPException, UploadFile

from app.core.config import settings

_ELEVENLABS_STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"

# Scribe marks non-speech sounds as "(music)", "[laughter]", etc. — in whatever
# language it guessed, so silence can come back as "(Musik)". Those tags are
# not words the user said and must never reach the chat parser.
_AUDIO_EVENT_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")


def _clean_transcript(text: str) -> str:
    return re.sub(r"\s+", " ", _AUDIO_EVENT_RE.sub(" ", text)).strip()


async def transcribe_audio(file: UploadFile) -> str:
    if not settings.elevenlabs_api_key:
        raise HTTPException(status_code=503, detail="ElevenLabs API key not configured")

    audio_bytes = await file.read()

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            _ELEVENLABS_STT_URL,
            headers={"xi-api-key": settings.elevenlabs_api_key},
            files={"file": (file.filename or "audio", audio_bytes, file.content_type or "audio/mpeg")},
            data={"model_id": "scribe_v1", "tag_audio_events": "false"},
        )

    if response.status_code != 200:
        raise HTTPException(
            status_code=response.status_code,
            detail=f"ElevenLabs transcription failed: {response.text}",
        )

    # Empty result (silence / noise only): the app treats it as "nothing heard".
    return _clean_transcript(response.json().get("text", ""))
