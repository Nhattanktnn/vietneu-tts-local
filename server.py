from __future__ import annotations

import asyncio
import gc
import hmac
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from log_buffer import install_log_capture, store as log_store
from tts_service import DEFAULT_PREVIEW_TEXT, VieNeuProService, encode_audio
from updater import (
    RESTART_EXIT_CODE,
    check_for_update,
    get_local_version_info,
    get_update_state,
    has_github_token,
    save_github_token,
    start_update,
)

install_log_capture()

STATIC_DIR = Path(__file__).parent / "static"
FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="8" fill="#18181b"/>'
    '<polygon points="12,9 23,16 12,23" fill="#ffffff"/>'
    "</svg>"
)
service: VieNeuProService | None = None

# Lightweight in-memory job registry for progress-tracked SRT / Dialogue / Long-text synthesis
MAX_JOBS = 12
MAX_JOB_AUDIO_BYTES = 80 * 1024 * 1024  # 80 MB total audio payload budget across cached jobs
JOB_AUDIO_TTL_SEC = 15 * 60.0           # Release audio payloads older than 15 minutes
jobs_lock = threading.Lock()
jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()


def _prune_job_payloads(keep_job_id: str | None = None) -> None:
    """Release audio_bytes from expired or oldest completed jobs so long sessions don't leak RAM."""
    now = time.monotonic()
    with jobs_lock:
        while len(jobs) > MAX_JOBS:
            jobs.popitem(last=False)
        for jid, j in jobs.items():
            if jid == keep_job_id or not j.get("audio_bytes"):
                continue
            finished_at = j.get("finished_at")
            if finished_at is not None and (now - finished_at) > JOB_AUDIO_TTL_SEC:
                j["audio_bytes"] = None
        total_bytes = sum(len(j["audio_bytes"]) for j in jobs.values() if j.get("audio_bytes"))
        if total_bytes > MAX_JOB_AUDIO_BYTES:
            for jid, j in jobs.items():
                if total_bytes <= MAX_JOB_AUDIO_BYTES:
                    break
                if jid == keep_job_id or not j.get("audio_bytes"):
                    continue
                total_bytes -= len(j["audio_bytes"])
                j["audio_bytes"] = None


def _create_job(kind: str, fmt: str, filename: str) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "kind": kind,
        "status": "running",
        "current": 0,
        "total": 1,
        "percent": 0,
        "message": "Đang chuẩn bị...",
        "error": None,
        "format": fmt,
        "filename": filename,
        "media_type": "audio/wav",
        "audio_bytes": None,
        "meta": {},
        "started_at": time.perf_counter(),
        "finished_at": None,
        "elapsed_sec": 0.0,
        "cancel_event": threading.Event(),
    }
    with jobs_lock:
        jobs[job_id] = job
    _prune_job_payloads(keep_job_id=job_id)
    return job


def _job_public(job: dict[str, Any]) -> dict[str, Any]:
    elapsed = job["elapsed_sec"] if job["status"] != "running" else round(time.perf_counter() - job["started_at"], 2)
    return {
        "id": job["id"],
        "kind": job["kind"],
        "status": job["status"],
        "current": job["current"],
        "total": job["total"],
        "percent": job["percent"],
        "message": job["message"],
        "error": job["error"],
        "format": job["format"],
        "filename": job["filename"],
        "size_bytes": len(job["audio_bytes"]) if job["audio_bytes"] else 0,
        "meta": job["meta"],
        "elapsed_sec": elapsed,
    }


# Desktop App lifecycle tracker: cleanly release ONNX RAM & exit Python when App Window closes
_clients_lock = threading.Lock()
_active_clients: dict[str, float] = {}
_ever_had_client = False
_bye_deadline: float | None = None
_last_client_activity = time.monotonic()
_server_ready_at = time.monotonic()
_shutting_down = False


def _clean_shutdown_now(reason: str) -> None:
    global _shutting_down, service
    with _clients_lock:
        if _shutting_down:
            return
        _shutting_down = True
    log_store.append(reason, level="INFO", source="system")
    try:
        if service is not None:
            service.engine = None
            service.preset_obj_cache.clear()
        import gc

        gc.collect()
    except Exception:
        pass
    os._exit(0)


def _start_app_lifecycle_watchdog() -> None:
    """In Desktop App mode, automatically free RAM and exit when all UI windows are closed."""
    if os.environ.get("VIENEU_APP_MODE") != "1":
        return
    if service is not None and not bool(service.settings.get("auto_exit_on_close", True)):
        return

    def _watch() -> None:
        global _bye_deadline
        while True:
            time.sleep(1.0)
            if _shutting_down:
                return
            # Never auto-exit while an in-app update or model download/switch is running
            upd_st = get_update_state().get("status")
            if upd_st in ("running", "restarting"):
                continue
            if service is not None and getattr(service, "is_switching_precision", False):
                continue

            now = time.monotonic()
            with _clients_lock:
                # Prune stale clients (95s > Chromium's 60s minimized background timer throttle)
                stale = [cid for cid, ts in _active_clients.items() if (now - ts) > 95.0]
                for cid in stale:
                    _active_clients.pop(cid, None)

                # Case 1: Window fired pagehide/beforeunload beacon and did not reload within 2.5s
                if _bye_deadline is not None and now >= _bye_deadline and len(_active_clients) == 0:
                    should_exit = "Cửa sổ giao diện đã đóng — giải phóng tài nguyên và tắt tiến trình nền."
                # Case 2: Browser crashed / killed without beacon (no heartbeat for 95s)
                elif _ever_had_client and len(_active_clients) == 0 and (now - _last_client_activity) > 95.0:
                    should_exit = "Không còn cửa sổ giao diện hoạt động — tự động giải phóng tiến trình nền."
                # Case 3: Splash screen closed early before UI ever connected (35s timeout)
                elif not _ever_had_client and (now - _server_ready_at) > 35.0:
                    should_exit = "Cửa sổ khởi động đã đóng trước khi kết nối — tự động tắt tiến trình nền."
                else:
                    should_exit = ""

            if should_exit:
                _clean_shutdown_now(should_exit)
                return

    threading.Thread(target=_watch, daemon=True).start()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global service, _server_ready_at
    # Re-attach after uvicorn initializes its own loggers so all HTTP access/error logs are captured
    install_log_capture()
    browser_name = os.environ.get("VIENEU_APP_BROWSER")
    if browser_name:
        log_store.append(f"Cửa sổ giao diện: {browser_name} (profile độc lập, tắt Force Dark & tiện ích mở rộng).", level="INFO", source="server")
    log_store.append("VieNeu-TTS Pro mở giao diện tức thì — đang nạp động cơ ONNX CPU ở nền...", level="INFO", source="server")
    service = VieNeuProService(async_init=True)
    _server_ready_at = time.monotonic()
    _start_app_lifecycle_watchdog()
    yield


app = FastAPI(
    title="VieNeu-TTS v3 Turbo Pro API",
    version="4.0.0",
    description=(
        "VieNeu-TTS v3 Turbo ONNX CPU bản nâng cấp toàn diện: chỉnh tốc độ giữ cao độ, "
        "đọc .srt khớp timeline (auto-fit), hội thoại đa giọng, đọc văn bản dài có thanh tiến trình, "
        "Streaming ~0.5s, Disk Cache, từ điển phát âm, lưu giọng Clone và OpenAI-compatible API."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Generation-Time-Ms",
        "X-Audio-Duration-Sec",
        "X-RTF",
        "X-Voice",
        "X-Sample-Rate",
        "X-Precision",
        "X-Cache",
    ],
)


def _require_service() -> VieNeuProService:
    if service is None:
        raise HTTPException(status_code=503, detail="VieNeu Pro chưa khởi động xong.")
    return service


def _check_api_key(authorization: str | None, x_api_key: str | None) -> None:
    svc = _require_service()
    expected = str(svc.settings.get("api_key", "")).strip()
    if not expected:
        return
    token = ""
    if x_api_key:
        token = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Thiếu hoặc sai api_key.")


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=25000)
    voice: str = Field("", description="Tên giọng sẵn hoặc mã giọng clone/trộn")
    speed: float | None = Field(None, ge=0.5, le=2.0, description="Tốc độ đọc (0.75-1.50)")
    pitch: float | None = Field(None, ge=-4.0, le=4.0, description="Cao độ giọng (-3 đến +3 bán cung)")
    temperature: float | None = Field(None, ge=0.1, le=1.5)
    use_ref_codes: bool | None = Field(None)
    clean_markdown: bool | None = Field(None)
    math_mode: bool | None = Field(None)
    normalize: bool | None = Field(None)
    use_cache: bool | None = Field(None)
    sample_rate: int | None = Field(None, description="48000 hoặc 24000")
    format: str = Field("wav", pattern="^(wav|mp3|ogg|opus)$")


class BlendVoiceRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    voice_a: str = Field(..., min_length=1)
    voice_b: str = Field(..., min_length=1)
    weight_a: float = Field(0.5, ge=0.05, le=0.95)


class OpenAISpeechRequest(BaseModel):
    model: str = Field("vieneu-v3-turbo")
    input: str = Field(..., min_length=1, max_length=25000)
    voice: str = Field("")
    speed: float = Field(1.0, ge=0.5, le=2.0)
    response_format: str = Field("wav", description="wav | mp3 | opus | ogg")


class DialogueJobRequest(BaseModel):
    script: str = Field(..., min_length=1, max_length=100000)
    default_voice: str = Field("")
    speed: float = Field(1.0, ge=0.5, le=2.0)
    temperature: float = Field(0.7, ge=0.1, le=1.5)
    pause_ms: int = Field(350, ge=0, le=3000)
    normalize: bool = Field(True)
    clean_markdown: bool = Field(True)
    sample_rate: int = Field(48000)
    format: str = Field("mp3", pattern="^(wav|mp3|ogg|opus)$")


class LongTextJobRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=200000)
    voice: str = Field("")
    speed: float = Field(1.0, ge=0.5, le=2.0)
    temperature: float = Field(0.7, ge=0.1, le=1.5)
    pause_ms: int = Field(300, ge=0, le=3000)
    normalize: bool = Field(True)
    clean_markdown: bool = Field(True)
    math_mode: bool = Field(False)
    sample_rate: int = Field(48000)
    format: str = Field("mp3", pattern="^(wav|mp3|ogg|opus)$")


class SrtTextJobRequest(BaseModel):
    srt_content: str = Field(..., min_length=1, max_length=500000)
    voice: str = Field("")
    speed: float = Field(1.0, ge=0.5, le=2.0)
    temperature: float = Field(0.7, ge=0.1, le=1.5)
    auto_fit: bool = Field(True)
    max_fit_speed: float = Field(1.35, ge=1.0, le=1.8)
    normalize: bool = Field(True)
    clean_markdown: bool = Field(True)
    sample_rate: int = Field(48000)
    format: str = Field("wav", pattern="^(wav|mp3|ogg|opus)$")


class PrecisionRequest(BaseModel):
    precision: str = Field(..., pattern="^(int8|fp32)$")


class DictionaryUpdateRequest(BaseModel):
    entries: dict[str, str]


class UpdateApplyRequest(BaseModel):
    force: bool = False


def _require_localhost(request: Request) -> None:
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        raise HTTPException(
            status_code=403,
            detail="Thao tác cập nhật phần mềm chỉ được phép thực hiện từ máy cục bộ (localhost).",
        )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(
        content=FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=604800"},
    )


@app.get("/health")
def health():
    svc = _require_service()
    ver = get_local_version_info()
    return {
        "status": "ok",
        "is_windows": os.name == "nt",
        "engine_ready": svc.is_ready,
        "engine_state": svc.engine_state,
        "engine_error": svc.engine_error,
        "fp32_cached": svc._has_local_onnx("fp32"),
        "version": ver["version"],
        "repo": ver["repo"],
        "model": "VieNeu-TTS v3 Turbo Pro (ONNX CPU)",
        "precision": svc.precision,
        "threads": svc.threads,
        "sample_rate": svc.sample_rate,
        "output_sample_rate": svc.settings.get("output_sample_rate", 48000),
        "default_voice": svc.default_voice,
        "preset_voices": len(svc.preset_voices),
        "pack_voices": len(svc.pack_voices),
        "custom_voices": len(svc.custom_voices),
        "total_voices": len(svc.preset_voices) + len(svc.pack_voices) + len(svc.custom_voices),
        "dictionary_entries": len(svc.dictionary),
        "cache": svc.cache.stats(),
        "api_key_protected": bool(str(svc.settings.get("api_key", "")).strip()),
    }


@app.get("/v1/voices")
def list_voices():
    svc = _require_service()
    return {
        "default_voice": svc.default_voice,
        "precision": svc.precision,
        "voices": svc.list_all_voices(),
    }


@app.get("/v1/voices/{voice_id:path}/preview-stream")
async def preview_voice_stream(voice_id: str, request: Request, text: str | None = None):
    """Low-latency streaming preview (~0.4s TTFA, backed by Disk Cache)."""
    svc = _require_service()
    sample_text = (text or "").strip() or DEFAULT_PREVIEW_TEXT
    cancel_ev = threading.Event()
    try:
        gen, meta = svc.stream_pcm(
            sample_text,
            voice=voice_id,
            temperature=0.65,
            speed=1.0,
            pitch=0.0,
            clean_markdown=True,
            normalize=True,
            use_cache=True,
            target_sr=24000,
            cancel_event=cancel_ev,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def async_wrapper():
        try:
            for chunk in gen:
                if await request.is_disconnected():
                    cancel_ev.set()
                    break
                yield chunk
        finally:
            cancel_ev.set()

    return StreamingResponse(
        async_wrapper(),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(meta["sample_rate"]),
            "X-Cache": meta["cache"],
            "X-Precision": meta["precision"],
            "Cache-Control": "no-cache",
        },
    )


@app.get("/v1/voices/{voice_id:path}/preview")
def preview_voice(voice_id: str, text: str | None = None):
    svc = _require_service()
    try:
        mp3_bytes, from_cache = svc.get_voice_preview_mp3(voice_id, custom_text=text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tạo mẫu nghe thử: {exc}") from exc
    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers={
            "X-Cache": "HIT" if from_cache else "MISS",
            "Cache-Control": "public, max-age=86400",
        },
    )


async def _save_upload_stream(upload: UploadFile) -> tuple[str, int]:
    suffix = Path(upload.filename or "ref.wav").suffix or ".wav"
    total_bytes = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            tmp.write(chunk)
            total_bytes += len(chunk)
    if total_bytes == 0:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise HTTPException(status_code=400, detail="File ghi âm mẫu trống.")
    return tmp_path, total_bytes


@app.post("/v1/voices/custom")
async def create_custom_voice(
    name: str = Form(...),
    ref_audio: UploadFile = File(...),
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    tmp_path, _sz = await _save_upload_stream(ref_audio)
    orig_name = ref_audio.filename or "ref.wav"
    try:
        info = await asyncio.to_thread(
            svc.enroll_custom_voice,
            name,
            tmp_path,
            original_filename=orig_name,
        )
        return {"status": "ok", "voice": info}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi lưu giọng clone: {exc}") from exc
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@app.post("/v1/voices/custom/job")
async def start_custom_voice_job(
    name: str = Form(...),
    ref_audio: UploadFile = File(...),
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    """Progress-tracked voice cloning job — supports >1 minute audio files with zero timeout."""
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    if not name.strip():
        raise HTTPException(status_code=400, detail="Tên giọng clone không được để trống.")
    tmp_path, total_bytes = await _save_upload_stream(ref_audio)
    orig_name = ref_audio.filename or "ref.wav"

    job = _create_job("clone", "voice", orig_name)
    job["message"] = f"Đã tải lên {total_bytes / (1024 * 1024):.1f} MB — đang chuẩn bị phân tích..."

    def _run_clone() -> None:
        def on_progress(cur: int, tot: int, msg: str) -> None:
            job["current"] = cur
            job["total"] = max(tot, 1)
            job["percent"] = int(round((cur / max(tot, 1)) * 100))
            job["message"] = msg

        try:
            info = svc.enroll_custom_voice(
                name,
                tmp_path,
                original_filename=orig_name,
                progress_cb=on_progress,
                cancel_event=job["cancel_event"],
            )
            job["meta"] = {"voice": info}
            job["percent"] = 100
            job["status"] = "done"
            job["message"] = "Hoàn tất lưu giọng Clone!"
        except InterruptedError:
            job["status"] = "cancelled"
            job["message"] = "Đã hủy tác vụ clone giọng."
        except Exception as exc:
            job["status"] = "error"
            job["error"] = str(exc)
            job["message"] = f"Lỗi: {exc}"
        finally:
            job["elapsed_sec"] = round(time.perf_counter() - job["started_at"], 2)
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    threading.Thread(target=_run_clone, daemon=True).start()
    return _job_public(job)


# ---------- In-App Auto-Update Endpoints (GitHub Releases) ----------
@app.get("/v1/update/check")
def api_check_update():
    local = get_local_version_info()
    try:
        data = check_for_update()
        return {"ok": True, "needs_token": False, **data}
    except Exception as exc:
        msg = str(exc)
        needs_token = ("Private" in msg) or ("404" in msg) or ("401" in msg) or ("Token" in msg)
        return {
            "ok": False,
            "needs_token": needs_token,
            "error": msg,
            "repo": local["repo"],
            "current_version": local["version"],
            "latest_version": local["version"],
            "has_update": False,
            "has_github_token": has_github_token(),
            "release_url": f"https://github.com/{local['repo']}/releases",
        }


@app.get("/v1/update/status")
def api_update_status():
    return {
        **get_update_state(),
        "local": get_local_version_info(),
        "has_github_token": has_github_token(),
    }


class UpdateTokenRequest(BaseModel):
    github_token: str = ""


@app.post("/v1/update/token")
def api_set_update_token(
    req: UpdateTokenRequest,
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _require_localhost(request)
    _check_api_key(authorization, x_api_key)
    saved = save_github_token(req.github_token)
    if service is not None:
        service.settings["github_token"] = req.github_token.strip()
    return {"status": "ok", "has_github_token": saved}


@app.post("/v1/update/apply")
def api_apply_update(
    req: UpdateApplyRequest,
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _require_localhost(request)
    _check_api_key(authorization, x_api_key)
    return start_update(force=req.force)


# ---------- System Console Logs & Power Controls (Localhost only) ----------
@app.get("/v1/system/logs")
def api_get_system_logs(request: Request, since: int = 0):
    _require_localhost(request)
    data = log_store.get_entries(since=max(0, int(since)))
    data["pid"] = os.getpid()
    data["app_mode"] = os.environ.get("VIENEU_APP_MODE") == "1"
    data["supervised"] = os.environ.get("VIENEU_SUPERVISED") == "1"
    return data


@app.delete("/v1/system/logs")
def api_clear_system_logs(request: Request):
    _require_localhost(request)
    log_store.clear()
    return {"status": "ok"}


@app.post("/v1/system/restart")
def api_restart_server(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _require_localhost(request)
    _check_api_key(authorization, x_api_key)
    log_store.append("Người dùng yêu cầu khởi động lại server...", level="INFO", source="system")

    def _do_restart() -> None:
        time.sleep(0.6)
        os._exit(RESTART_EXIT_CODE)

    threading.Thread(target=_do_restart, daemon=True).start()
    return {"status": "restarting", "supervised": os.environ.get("VIENEU_SUPERVISED") == "1"}


async def _extract_client_id(request: Request) -> str:
    try:
        raw = await request.body()
        if raw:
            data = json.loads(raw.decode("utf-8", errors="ignore"))
            if isinstance(data, dict) and data.get("client_id"):
                return str(data["client_id"])[:64]
    except Exception:
        pass
    return "default"


@app.post("/v1/system/heartbeat")
async def api_client_heartbeat(request: Request):
    global _ever_had_client, _bye_deadline, _last_client_activity
    _require_localhost(request)
    cid = await _extract_client_id(request)
    now = time.monotonic()
    with _clients_lock:
        _active_clients[cid] = now
        _ever_had_client = True
        _last_client_activity = now
        _bye_deadline = None
    return {"ok": True, "clients": len(_active_clients)}


@app.post("/v1/system/client-bye")
async def api_client_bye(request: Request):
    global _bye_deadline, _last_client_activity
    _require_localhost(request)
    cid = await _extract_client_id(request)
    now = time.monotonic()
    with _clients_lock:
        _active_clients.pop(cid, None)
        _last_client_activity = now
        if len(_active_clients) == 0:
            # 2.5s grace window so F5 / page reload seamlessly cancels shutdown while freeing RAM quickly on close
            _bye_deadline = now + 2.5
    return {"ok": True, "remaining": len(_active_clients)}


@app.post("/v1/system/shutdown")
def api_shutdown_server(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _require_localhost(request)
    _check_api_key(authorization, x_api_key)

    def _do_exit() -> None:
        time.sleep(0.4)
        _clean_shutdown_now("Người dùng yêu cầu tắt phần mềm VieNeu-TTS Pro.")

    threading.Thread(target=_do_exit, daemon=True).start()
    return {"status": "shutting_down"}


def _resolve_vbs_launcher() -> Path | None:
    base = Path(__file__).parent.resolve()
    for cand in (base.parent / "VieNeu-TTS Pro.vbs", base / "VieNeu-TTS Pro.vbs"):
        if cand.is_file():
            return cand
    return None


@app.post("/v1/system/desktop-shortcut")
def api_create_desktop_shortcut(request: Request):
    """Create 'VieNeu-TTS Pro.lnk' on the Windows Desktop pointing to VieNeu-TTS Pro.vbs."""
    _require_localhost(request)
    if os.name != "nt":
        raise HTTPException(status_code=400, detail="Tính năng tạo lối tắt Desktop chỉ hỗ trợ trên Windows.")
    vbs_launcher = _resolve_vbs_launcher()
    if vbs_launcher is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp khởi chạy VieNeu-TTS Pro.vbs.")
    wscript = shutil.which("wscript.exe") or shutil.which("wscript") or str(
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wscript.exe"
    )
    if not Path(wscript).is_file():
        raise HTTPException(status_code=500, detail="Không tìm thấy Windows Script Host (wscript.exe).")

    def _vbs_esc(val: str) -> str:
        return val.replace('"', '""')

    script_body = (
        'Set shell = CreateObject("WScript.Shell")\r\n'
        'desktopDir = shell.SpecialFolders("Desktop")\r\n'
        'shortcutPath = desktopDir & "\\VieNeu-TTS Pro.lnk"\r\n'
        'Set sc = shell.CreateShortcut(shortcutPath)\r\n'
        'sc.TargetPath = "wscript.exe"\r\n'
        f'sc.Arguments = Chr(34) & "{_vbs_esc(str(vbs_launcher))}" & Chr(34)\r\n'
        f'sc.WorkingDirectory = "{_vbs_esc(str(vbs_launcher.parent))}"\r\n'
        'sc.Description = "VieNeu-TTS Pro - Studio Giong Noi Tieng Viet ONNX CPU"\r\n'
        'sc.IconLocation = "%SystemRoot%\\System32\\shell32.dll,168"\r\n'
        'sc.Save\r\n'
    )
    tmp_vbs: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".vbs") as f:
            # UTF-16LE with BOM ensures Vietnamese Unicode folder paths work reliably in wscript.exe
            f.write(script_body.encode("utf-16"))
            tmp_vbs = f.name
        res = subprocess.run(
            [wscript, "//B", "//Nologo", tmp_vbs],
            capture_output=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0:
            raise RuntimeError(f"wscript.exe thoát với mã lỗi {res.returncode}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không thể tạo lối tắt Desktop: {exc}") from exc
    finally:
        if tmp_vbs:
            try:
                os.remove(tmp_vbs)
            except OSError:
                pass

    log_store.append(f"Đã tạo lối tắt 'VieNeu-TTS Pro' trên Desktop -> {vbs_launcher}", level="INFO", source="system")
    return {
        "status": "ok",
        "target": str(vbs_launcher),
        "message": "Đã tạo lối tắt 'VieNeu-TTS Pro' ngoài Desktop! (Có thể kéo ghim xuống Taskbar)",
    }


@app.post("/v1/voices/blend")
def create_blended_voice(
    req: BlendVoiceRequest,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    try:
        info = svc.blend_voices(req.name, req.voice_a, req.voice_b, req.weight_a)
        return {"status": "ok", "voice": info}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi trộn giọng: {exc}") from exc


@app.delete("/v1/voices/custom/{voice_id}")
def remove_custom_voice(
    voice_id: str,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    if not svc.delete_custom_voice(voice_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy giọng clone này.")
    return {"status": "ok", "deleted": voice_id}


@app.get("/v1/dictionary")
def get_dictionary():
    svc = _require_service()
    return {"entries": svc.dictionary}


@app.post("/v1/dictionary")
def set_dictionary(
    req: DictionaryUpdateRequest,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    updated = svc.update_dictionary(req.entries)
    return {"status": "ok", "entries": updated}


@app.post("/v1/switch-precision")
async def switch_precision(
    req: PrecisionRequest,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    try:
        res = await asyncio.to_thread(svc.switch_precision, req.precision)
        log_store.append(
            f"Đã chuyển sang mô hình {res['precision'].upper()} ({res['reload_sec']}s)",
            level="INFO",
            source="model",
        )
        return res
    except Exception as exc:
        err_msg = str(exc) or exc.__class__.__name__
        log_store.append(f"Lỗi chuyển sang {req.precision.upper()}: {err_msg}", level="ERROR", source="model")
        raise HTTPException(
            status_code=500,
            detail=f"Không thể chuyển sang {req.precision.upper()}: {err_msg}",
        ) from exc


@app.delete("/v1/cache")
def clear_cache(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    removed = svc.cache.clear()
    return {"status": "ok", "removed": removed}


def _audio_response_headers(meta: dict[str, Any], out_sr: int, filename: str) -> dict[str, str]:
    return {
        "Content-Disposition": f'inline; filename="{filename}"',
        "X-Voice": meta["voice"].encode("ascii", "ignore").decode("ascii") or "preset",
        "X-Sample-Rate": str(out_sr),
        "X-Precision": meta["precision"],
        "X-Cache": meta["cache"],
        "X-Generation-Time-Ms": f"{meta['gen_sec'] * 1000:.1f}",
        "X-Audio-Duration-Sec": f"{meta['dur_sec']:.2f}",
        "X-RTF": f"{meta['rtf']:.3f}",
    }


@app.post("/v1/tts")
def tts_endpoint(
    req: TTSRequest,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    try:
        audio, meta = svc.synthesize(
            req.text,
            voice=req.voice,
            speed=req.speed,
            pitch=req.pitch,
            temperature=req.temperature,
            use_ref_codes=req.use_ref_codes,
            clean_markdown=req.clean_markdown,
            math_mode=req.math_mode,
            normalize=req.normalize,
            use_cache=req.use_cache,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tổng hợp giọng nói: {exc}") from exc

    target_sr = req.sample_rate or int(svc.settings.get("output_sample_rate", 48000))
    payload, media_type, out_sr = encode_audio(audio, svc.sample_rate, target_sr=target_sr, fmt=req.format)
    del audio
    ext = "ogg" if req.format in ("ogg", "opus") else req.format
    return Response(
        content=payload,
        media_type=media_type,
        headers=_audio_response_headers(meta, out_sr, f"vieneu_pro.{ext}"),
    )


@app.post("/v1/tts-stream")
async def tts_stream_endpoint(
    req: TTSRequest,
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    cancel_ev = threading.Event()

    try:
        gen, meta = svc.stream_pcm(
            req.text,
            voice=req.voice,
            speed=req.speed,
            pitch=req.pitch,
            temperature=req.temperature,
            use_ref_codes=req.use_ref_codes,
            clean_markdown=req.clean_markdown,
            math_mode=req.math_mode,
            normalize=req.normalize,
            use_cache=req.use_cache,
            target_sr=req.sample_rate,
            cancel_event=cancel_ev,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def async_wrapper():
        try:
            for chunk in gen:
                if await request.is_disconnected():
                    cancel_ev.set()
                    break
                yield chunk
        finally:
            cancel_ev.set()

    return StreamingResponse(
        async_wrapper(),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(meta["sample_rate"]),
            "X-Precision": meta["precision"],
            "X-Cache": meta["cache"],
            "X-Voice": meta["voice"].encode("ascii", "ignore").decode("ascii") or "preset",
            "Cache-Control": "no-cache",
        },
    )


@app.post("/v1/audio/speech")
def openai_speech_endpoint(
    req: OpenAISpeechRequest,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    fmt = req.response_format.lower().strip()
    if fmt not in ("wav", "mp3", "ogg", "opus"):
        fmt = "wav"
    try:
        audio, meta = svc.synthesize(req.input, voice=req.voice, speed=req.speed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi tổng hợp giọng nói: {exc}") from exc

    target_sr = int(svc.settings.get("output_sample_rate", 48000))
    payload, media_type, out_sr = encode_audio(audio, svc.sample_rate, target_sr=target_sr, fmt=fmt)
    del audio
    ext = "ogg" if fmt in ("ogg", "opus") else fmt
    return Response(
        content=payload,
        media_type=media_type,
        headers=_audio_response_headers(meta, out_sr, f"speech.{ext}"),
    )


# ---------- Progress-tracked Jobs: SRT, Multi-Voice Dialogue, Long Text ----------
def _run_job_thread(job: dict[str, Any], worker_fn, fmt: str, sample_rate: int) -> None:
    svc = _require_service()

    def on_progress(cur: int, tot: int, msg: str) -> None:
        job["current"] = cur
        job["total"] = max(tot, 1)
        job["percent"] = int(round((cur / max(tot, 1)) * 100))
        job["message"] = msg

    try:
        audio, meta = worker_fn(on_progress, job["cancel_event"])
        payload, media_type, out_sr = encode_audio(audio, svc.sample_rate, target_sr=sample_rate, fmt=fmt)
        del audio
        job["audio_bytes"] = payload
        job["media_type"] = media_type
        job["meta"] = {**meta, "sample_rate": out_sr}
        job["percent"] = 100
        job["status"] = "done"
        job["message"] = "Hoàn tất!"
    except InterruptedError:
        job["status"] = "cancelled"
        job["message"] = "Đã hủy."
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        job["message"] = f"Lỗi: {exc}"
    finally:
        job["finished_at"] = time.monotonic()
        job["elapsed_sec"] = round(time.perf_counter() - job["started_at"], 2)
        _prune_job_payloads(keep_job_id=job["id"])
        gc.collect()


@app.post("/v1/jobs/srt")
def start_srt_job(
    req: SrtTextJobRequest,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    ext = "ogg" if req.format in ("ogg", "opus") else req.format
    job = _create_job("srt", req.format, f"dubbing_srt.{ext}")

    def work(cb, cancel_ev):
        return svc.synthesize_srt(
            req.srt_content,
            voice=req.voice,
            speed=req.speed,
            temperature=req.temperature,
            auto_fit=req.auto_fit,
            max_fit_speed=req.max_fit_speed,
            normalize=req.normalize,
            clean_markdown=req.clean_markdown,
            cancel_event=cancel_ev,
            progress_cb=cb,
        )

    threading.Thread(target=_run_job_thread, args=(job, work, req.format, req.sample_rate), daemon=True).start()
    return _job_public(job)


@app.post("/v1/jobs/dialogue")
def start_dialogue_job(
    req: DialogueJobRequest,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    ext = "ogg" if req.format in ("ogg", "opus") else req.format
    job = _create_job("dialogue", req.format, f"dialogue.{ext}")

    def work(cb, cancel_ev):
        return svc.synthesize_dialogue(
            req.script,
            default_voice=req.default_voice,
            speed=req.speed,
            temperature=req.temperature,
            pause_ms=req.pause_ms,
            normalize=req.normalize,
            clean_markdown=req.clean_markdown,
            cancel_event=cancel_ev,
            progress_cb=cb,
        )

    threading.Thread(target=_run_job_thread, args=(job, work, req.format, req.sample_rate), daemon=True).start()
    return _job_public(job)


@app.post("/v1/jobs/long-text")
def start_long_text_job(
    req: LongTextJobRequest,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    _check_api_key(authorization, x_api_key)
    svc = _require_service()
    ext = "ogg" if req.format in ("ogg", "opus") else req.format
    job = _create_job("long_text", req.format, f"audiobook.{ext}")

    def work(cb, cancel_ev):
        return svc.synthesize_long_text(
            req.text,
            voice=req.voice,
            speed=req.speed,
            temperature=req.temperature,
            pause_ms=req.pause_ms,
            normalize=req.normalize,
            clean_markdown=req.clean_markdown,
            math_mode=req.math_mode,
            cancel_event=cancel_ev,
            progress_cb=cb,
        )

    threading.Thread(target=_run_job_thread, args=(job, work, req.format, req.sample_rate), daemon=True).start()
    return _job_public(job)


@app.get("/v1/jobs/{job_id}")
def get_job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return _job_public(job)


@app.post("/v1/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    job["cancel_event"].set()
    return {"status": "cancelling", "id": job_id}


@app.get("/v1/jobs/{job_id}/download")
def download_job_audio(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    if job["status"] != "done" or not job["audio_bytes"]:
        raise HTTPException(status_code=409, detail="Tác vụ chưa hoàn tất.")
    return Response(
        content=job["audio_bytes"],
        media_type=job["media_type"],
        headers={"Content-Disposition": f'inline; filename="{job["filename"]}"'},
    )
