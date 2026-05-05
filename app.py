"""
VoxCPM2 streaming TTS web API — ตัวเลือกสอดคล้องกับ test.ipynb / README
รัน: cd /FILM/voxcpm && uvicorn web.app:app --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Generator

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

_app_dir = Path(__file__).resolve().parent
_model_lock = threading.Lock()
_model: Any = None


def get_model():
    global _model
    with _model_lock:
        if _model is None:
            from voxcpm import VoxCPM

            path = os.environ.get("VOXCPM_MODEL_PATH", "openbmb/VoxCPM2")
            load_denoiser = os.environ.get("VOXCPM_LOAD_DENOISER", "").lower() in (
                "1",
                "true",
                "yes",
            )
            _model = VoxCPM.from_pretrained(path, load_denoiser=load_denoiser)
        return _model


app = FastAPI(title="VoxCPM2 Stream TTS")


@app.post("/api/tts/stream")
def tts_stream(
    text: str = Form(...),
    cfg_value: float = Form(2.0),
    inference_timesteps: int = Form(20),
    prompt_text: str | None = Form(None),
    reference_wav: UploadFile | None = File(None),
    prompt_wav: UploadFile | None = File(None),
):
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    ref_path: str | None = None
    prompt_path: str | None = None
    temp_paths: list[str] = []

    try:
        if reference_wav is not None and reference_wav.filename:
            suffix = Path(reference_wav.filename).suffix or ".wav"
            fd, ref_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            temp_paths.append(ref_path)
            data = reference_wav.file.read()
            with open(ref_path, "wb") as f:
                f.write(data)

        if prompt_wav is not None and prompt_wav.filename:
            suffix = Path(prompt_wav.filename).suffix or ".wav"
            fd, prompt_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            temp_paths.append(prompt_path)
            data = prompt_wav.file.read()
            with open(prompt_path, "wb") as f:
                f.write(data)

        pt_raw = (prompt_text or "").strip()
        if prompt_path and not pt_raw:
            raise HTTPException(
                status_code=400,
                detail="ต้องใส่ prompt_text เมื่อแนบ prompt_wav (ultimate cloning)",
            )
        if pt_raw and not prompt_path:
            raise HTTPException(
                status_code=400,
                detail="ต้องแนบ prompt_wav เมื่อใส่ prompt_text",
            )

        pt = pt_raw or None

        kwargs: dict[str, Any] = {
            "text": text,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
        }
        if ref_path:
            kwargs["reference_wav_path"] = ref_path
        if prompt_path and pt:
            kwargs["prompt_wav_path"] = prompt_path
            kwargs["prompt_text"] = pt

        model = get_model()
        sr = int(model.tts_model.sample_rate)

        def ndjson_chunks() -> Generator[bytes, None, None]:
            try:
                for chunk in model.generate_streaming(**kwargs):
                    arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
                    if arr.size == 0:
                        continue
                    arr = np.ascontiguousarray(arr)
                    line = json.dumps(
                        {
                            "sr": sr,
                            "pcm": base64.b64encode(arr.tobytes()).decode("ascii"),
                        },
                        ensure_ascii=False,
                    )
                    yield (line + "\n").encode("utf-8")
            except Exception as e:
                message = str(e).strip()
                if not message:
                    message = f"{type(e).__name__}: exception raised without message"
                err = json.dumps(
                    {"error": message, "error_type": type(e).__name__},
                    ensure_ascii=False,
                )
                yield (err + "\n").encode("utf-8")
            finally:
                for p in temp_paths:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

        return StreamingResponse(
            ndjson_chunks(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except HTTPException:
        for p in temp_paths:
            try:
                os.unlink(p)
            except OSError:
                pass
        raise


app.mount(
    "/",
    StaticFiles(directory=str(_app_dir / "static"), html=True),
    name="static",
)
