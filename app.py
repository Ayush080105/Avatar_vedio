from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
import subprocess
import uuid
import os
import sys

app = FastAPI()

@app.post("/lip-sync")
async def lip_sync(
    image: UploadFile = File(...),
    audio: UploadFile = File(...)
):
    uid = str(uuid.uuid4())

    img = f"{uid}.jpg"
    aud = f"{uid}.wav"
    base = f"{uid}.mp4"
    out = f"{uid}_out.mp4"

    # Save files
    with open(img, "wb") as f:
        f.write(await image.read())

    with open(aud, "wb") as f:
        f.write(await audio.read())

    # Get audio duration (seconds)
    result = subprocess.run(
        ["ffprobe", "-v", "error",
         "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", aud],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    duration = float(result.stdout.strip())

    # Image → still video (match audio duration)
    await run_in_threadpool(
        subprocess.run,
        [
            "ffmpeg", "-y", "-loop", "1", "-i", img,
            "-t", str(duration),
            "-pix_fmt", "yuv420p",
            base
        ],
        True
    )

    # Lip sync (IMPORTANT: same Python)
    await run_in_threadpool(
        subprocess.run,
        [
            sys.executable, "inference.py",
            "--checkpoint_path", "checkpoints/wav2lip.pth",
            "--face", base,
            "--audio", aud,
            "--outfile", out
        ],
        True
    )

    return FileResponse(
        out,
        media_type="video/mp4",
        filename="lip_sync.mp4"
    )
