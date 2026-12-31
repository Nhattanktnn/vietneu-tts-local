from __future__ import annotations

import gc
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Generator

import numpy as np
import soundfile as sf

from audio_utils import (
    apply_edge_fade,
    apply_speed,
    apply_speed_and_pitch,
    extract_best_prosody_window,
    normalize_loudness,
    score_prosody_expressiveness,
    split_active_speech_chunks,
)
from srt_utils import parse_dialogue, parse_srt, split_long_text_segments
from text_cleaner import clean_text_for_tts

BASE_DIR = Path(__file__).parent.resolve()
SETTINGS_PATH = BASE_DIR / "settings.json"
DICTIONARY_PATH = BASE_DIR / "dictionary.json"
CACHE_DIR = BASE_DIR / "cache"
PREVIEWS_DIR = CACHE_DIR / "previews"
CUSTOM_VOICES_DIR = BASE_DIR / "custom_voices"
VOICE_PACKS_DIR = BASE_DIR / "voice_packs"
DEFAULT_PREVIEW_TEXT = "Xin chào! Đây là giọng mẫu tiếng Việt để bạn nghe thử độ phù hợp trước khi sử dụng."

_ENCODER_PAD_CODE = 455
_REQUIRED_ONNX_GRAPH_FILES = (
    "vieneu_prefill.onnx",
    "vieneu_decode_step.onnx",
    "vieneu_acoustic_cached.onnx",
    "vieneu_backbone_shared.data",
    "vieneu_v3_heads.npz",
    "config.json",
    "tokenizer.json",
)


def _strip_encoder_pad_frame(codes: Any) -> Any:
    """Drop trailing encoder pad frame (codebook-0 == 455) without eagerly importing vieneu_utils."""
    if codes is None:
        return None
    arr = np.asarray(codes)
    if arr.ndim == 2 and arr.shape[0] > 1 and int(arr[-1, 0]) == _ENCODER_PAD_CODE:
        return arr[:-1]
    return arr


def _sync_hf_cache_env() -> Path:
    """Ensure HF_HUB_CACHE points to local portable models/hf_cache (both os.environ and loaded huggingface_hub)."""
    local_hf_cache = BASE_DIR / "models" / "hf_cache"
    if not os.environ.get("HF_HUB_CACHE"):
        local_hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(local_hf_cache)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    cache_path = Path(os.environ["HF_HUB_CACHE"])

    # Sync already-imported huggingface_hub constants so downloads always target the portable folder
    for mod_name in ("huggingface_hub.constants", "huggingface_hub.file_download", "huggingface_hub"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "HF_HUB_CACHE"):
            try:
                setattr(mod, "HF_HUB_CACHE", str(cache_path))
            except Exception:
                pass
    return cache_path


def _set_hf_offline(offline: bool) -> None:
    """Toggle Hugging Face offline mode in both os.environ and cached huggingface_hub module constants.

    huggingface_hub reads HF_HUB_OFFLINE only once at import time; updating os.environ alone leaves
    constants.HF_HUB_OFFLINE stuck at True, which previously broke switching INT8 -> FP32 online.
    """
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        # Ensure TLS trust store is configured for Windows embedded Python before online downloads
        if not os.environ.get("REQUESTS_CA_BUNDLE") and not os.environ.get("SSL_CERT_FILE"):
            try:
                import certifi

                ca_path = certifi.where()
                if ca_path and os.path.isfile(ca_path):
                    os.environ["REQUESTS_CA_BUNDLE"] = ca_path
                    os.environ["SSL_CERT_FILE"] = ca_path
            except Exception:
                pass

    for mod_name in (
        "huggingface_hub.constants",
        "huggingface_hub.file_download",
        "huggingface_hub.hf_api",
        "huggingface_hub._snapshot_download",
        "huggingface_hub",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "HF_HUB_OFFLINE"):
            try:
                setattr(mod, "HF_HUB_OFFLINE", bool(offline))
            except Exception:
                pass


def _classify_voice_metadata(
    vid: str,
    display_name: str,
    raw_gender: str = "",
    raw_region: str = "",
    raw_desc: str = "",
    vtype: str = "preset",
) -> dict[str, Any]:
    blob = f"{vid} {display_name} {raw_desc}".lower()

    g = str(raw_gender or "").strip().lower()
    if g in ("male", "nam", "m"):
        gender, gender_label = "male", "Nam"
    elif g in ("female", "nữ", "nu", "f"):
        gender, gender_label = "female", "Nữ"
    elif " nữ" in blob or "nữ ·" in blob or "- nữ" in blob:
        gender, gender_label = "female", "Nữ"
    elif " nam" in blob or "nam ·" in blob:
        gender, gender_label = "male", "Nam"
    else:
        gender, gender_label = "other", "Tùy chỉnh"

    r = str(raw_region or "").strip()
    if r in ("Bắc", "Trung", "Nam"):
        region = r
    elif "· bắc" in blob or "hn -" in blob or "miền bắc" in blob or "hà nội" in blob:
        region = "Bắc"
    elif "· trung" in blob or "miền trung" in blob or "huế" in blob:
        region = "Trung"
    elif "· nam" in blob or "miền nam" in blob or "sài gòn" in blob:
        region = "Nam"
    else:
        region = "Phổ thông"

    traits: list[str] = []
    if vtype == "custom":
        traits.append("Clone / Trộn")
    if "__excited" in vid.lower() or "hào hứng" in blob or "tiktok" in blob or "theanh28" in blob or "review" in blob or "kiến thức" in blob:
        traits.append("Hào hứng")
    if "__calm" in vid.lower() or "điềm tĩnh" in blob:
        traits.append("Điềm tĩnh")
    if "tin tức" in blob or "thời sự" in blob or " mc" in blob:
        traits.append("Tin tức")
    if "kể chuyện" in blob or "đọc truyện" in blob or "ngọc ngạn" in blob or "thiện tâm" in blob:
        traits.append("Kể chuyện")
    if "cảm xúc" in blob:
        traits.append("Cảm xúc")
    if any(k in blob for k in ("doraemon", "tào tháo", "cuppy", "trợ lý", "adam bựa", "mark rober", "tấu hề")):
        traits.append("Nhân vật")
    if not traits or (traits == ["Clone / Trộn"]):
        if vtype != "custom":
            traits.append("Tự nhiên")

    # Strip technical LoRA suffix from descriptions
    clean_desc = re.sub(r"\s*[—-]\s*Saydi Clone LoRA.*$", "", str(raw_desc or ""), flags=re.IGNORECASE).strip()
    if clean_desc.lower() == display_name.lower():
        clean_desc = ""

    return {
        "gender": gender,
        "gender_label": gender_label,
        "region": region,
        "traits": traits,
        "style": traits[0] if traits else "Tự nhiên",
        "description": clean_desc or f"{gender_label} · {region} · {', '.join(traits)}",
    }

DEFAULT_SETTINGS: dict[str, Any] = {
    "host": "0.0.0.0",
    "port": 8001,
    "precision": "int8",
    "threads": "auto",
    "default_voice": "Mai Anh",
    "default_temperature": 0.7,
    "default_speed": 1.0,
    "use_ref_codes": True,
    "apply_watermark": False,
    "normalize_loudness": True,
    "output_sample_rate": 48000,
    "clean_markdown": True,
    "math_mode": False,
    "warmup_on_start": True,
    "cache_enabled": True,
    "cache_max_mb": 200,
    "api_key": "",
    "open_browser": True,
    "auto_exit_on_close": True,
    "github_token": "",
}


def load_settings() -> dict[str, Any]:
    cfg = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.exists():
        try:
            user_cfg = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(user_cfg, dict):
                cfg.update(user_cfg)
        except Exception:
            pass
    if os.environ.get("VIENEU_PRECISION"):
        cfg["precision"] = os.environ["VIENEU_PRECISION"]
    if os.environ.get("VIENEU_API_KEY"):
        cfg["api_key"] = os.environ["VIENEU_API_KEY"]
    if os.environ.get("VIENEU_PORT"):
        cfg["port"] = int(os.environ["VIENEU_PORT"])
    return cfg


def save_settings(cfg: dict[str, Any]) -> None:
    SETTINGS_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def load_dictionary() -> dict[str, str]:
    if not DICTIONARY_PATH.exists():
        return {}
    try:
        data = json.loads(DICTIONARY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if str(k).strip()}
    except Exception:
        pass
    return {}


def save_dictionary(mapping: dict[str, str]) -> dict[str, str]:
    cleaned = {str(k).strip(): str(v).strip() for k, v in mapping.items() if str(k).strip() and str(v).strip()}
    DICTIONARY_PATH.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    return cleaned


def _resolve_threads(val: Any) -> int:
    if isinstance(val, int) and val > 0:
        return val
    if isinstance(val, str) and val.isdigit() and int(val) > 0:
        return int(val)
    logical = os.cpu_count() or 4
    return min(max(logical // 2, 1), 8)


def _slugify(name: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    if not base:
        base = f"voice_{int(time.time())}"
    return f"custom_{base}"


def encode_audio(
    audio: np.ndarray,
    src_sr: int,
    *,
    target_sr: int = 48000,
    fmt: str = "wav",
) -> tuple[bytes, str, int]:
    """Encode float32 waveform into WAV, MP3, or OGG (Opus) bytes."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    out_sr = int(target_sr) if target_sr in (24000, 48000) else src_sr
    if out_sr != src_sr and len(arr) > 0:
        import soxr

        arr = soxr.resample(arr, src_sr, out_sr, quality="HQ").astype(np.float32)

    fmt_l = (fmt or "wav").lower().strip()
    buf = io.BytesIO()
    if fmt_l == "mp3":
        sf.write(buf, arr, out_sr, format="MP3", subtype="MPEG_LAYER_III")
        return buf.getvalue(), "audio/mpeg", out_sr
    if fmt_l in ("ogg", "opus"):
        sf.write(buf, arr, out_sr, format="OGG", subtype="OPUS")
        return buf.getvalue(), "audio/ogg", out_sr
    sf.write(buf, arr, out_sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), "audio/wav", out_sr


class DiskAudioCache:
    """Persistent LRU disk cache storing 48 kHz Int16 PCM files."""

    def __init__(self, cache_dir: Path, max_mb: int = 200) -> None:
        self.cache_dir = cache_dir
        self.max_bytes = max(10, int(max_mb)) * 1024 * 1024
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.pcm"

    def get(self, key: str) -> np.ndarray | None:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            os.utime(p, None)
            raw = p.read_bytes()
            pcm16 = np.frombuffer(raw, dtype="<i2")
            return pcm16.astype(np.float32) / 32768.0
        except OSError:
            return None

    def put(self, key: str, audio: np.ndarray) -> None:
        if len(audio) == 0:
            return
        pcm16 = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1) * 32767.0, -32768, 32767).astype("<i2")
        raw = pcm16.tobytes()
        with self._lock:
            p = self._path(key)
            tmp = p.with_suffix(".tmp")
            try:
                tmp.write_bytes(raw)
                tmp.replace(p)
                self._evict_if_needed()
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _evict_if_needed(self) -> None:
        files = []
        total = 0
        for p in self.cache_dir.glob("*.pcm"):
            try:
                st = p.stat()
                files.append((st.st_mtime, st.st_size, p))
                total += st.st_size
            except OSError:
                pass
        if total <= self.max_bytes:
            return
        files.sort(key=lambda x: x[0])
        for _mtime, sz, p in files:
            if total <= self.max_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total -= sz
            except OSError:
                pass

    def stats(self) -> dict[str, Any]:
        files = list(self.cache_dir.glob("*.pcm"))
        total_bytes = sum(p.stat().st_size for p in files if p.exists())
        return {
            "entries": len(files),
            "size_mb": round(total_bytes / (1024 * 1024), 2),
            "max_mb": round(self.max_bytes / (1024 * 1024), 1),
        }

    def clear(self) -> int:
        count = 0
        with self._lock:
            for p in self.cache_dir.glob("*.pcm"):
                try:
                    p.unlink(missing_ok=True)
                    count += 1
                except OSError:
                    pass
        return count


class VieNeuProService:
    def __init__(self, *, async_init: bool = True) -> None:
        self.settings = load_settings()
        self.dictionary = load_dictionary()
        self.cache = DiskAudioCache(CACHE_DIR, max_mb=int(self.settings.get("cache_max_mb", 200)))
        PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
        CUSTOM_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        VOICE_PACKS_DIR.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._engine_ready = threading.Event()
        self.engine: Any = None
        self.engine_state: str = "loading"
        self.engine_error: str | None = None
        self.is_switching_precision: bool = False
        self.precision: str = str(self.settings.get("precision", "int8")).lower()
        self.threads: int = _resolve_threads(self.settings.get("threads", "auto"))
        self.sample_rate: int = 48000

        self.preset_voices: list[dict[str, Any]] = []
        self.preset_id_set: set[str] = set()
        self.preset_obj_cache: dict[str, Any] = {}
        self.pack_voices: dict[str, dict[str, Any]] = {}
        self.custom_voices: dict[str, dict[str, Any]] = {}
        self.default_voice: str = str(self.settings.get("default_voice", "Mai Anh"))

        self._preload_preset_catalog()
        self._load_voice_packs_from_disk()
        self._load_custom_voices_from_disk()

        if async_init:
            threading.Thread(target=self._bg_init_engine, daemon=True).start()
        else:
            self._bg_init_engine()

    @property
    def is_ready(self) -> bool:
        return self._engine_ready.is_set() and self.engine is not None

    def _preload_preset_catalog(self) -> None:
        """Read built-in voices_v3_turbo.json directly without eagerly importing vieneu/onnxruntime."""
        try:
            spec = importlib.util.find_spec("vieneu")
            if not spec or not spec.origin:
                return
            vjson = Path(spec.origin).parent / "assets" / "voices_v3_turbo.json"
            if not vjson.is_file():
                return
            data = json.loads(vjson.read_text(encoding="utf-8"))
            presets = data.get("presets", data) if isinstance(data, dict) else {}
            if not isinstance(presets, dict):
                return
            ordered = sorted(
                presets.items(),
                key=lambda kv: (kv[1].get("featured") is None, kv[1].get("featured") or 0)
                if isinstance(kv[1], dict)
                else (True, 0),
            )
            parsed: list[dict[str, Any]] = []
            for vid, raw_entry in ordered:
                if not isinstance(raw_entry, dict):
                    continue
                meta = _classify_voice_metadata(
                    vid,
                    vid,
                    raw_gender=raw_entry.get("gender", ""),
                    raw_region=raw_entry.get("region", ""),
                    raw_desc=raw_entry.get("description", vid),
                    vtype="preset",
                )
                parsed.append({
                    "id": vid,
                    "name": vid,
                    "label": f"{vid} — {meta['gender_label']} · {meta['region']} · {meta['style']}",
                    "type": "preset",
                    "featured": raw_entry.get("featured") is not None,
                    **meta,
                })
            if parsed:
                self.preset_voices = parsed
                self.preset_id_set = {v["id"] for v in parsed}
        except Exception:
            pass

    def _bg_init_engine(self) -> None:
        try:
            from log_buffer import store as log_store
        except Exception:
            log_store = None

        t0 = time.perf_counter()
        try:
            with self._lock:
                self._init_engine(self.precision)
            self.engine_state = "ready"
            self.engine_error = None
            self._engine_ready.set()
            elapsed = time.perf_counter() - t0
            total_v = len(self.preset_voices) + len(self.pack_voices) + len(self.custom_voices)
            if log_store is not None:
                log_store.append(
                    f"Động cơ giọng nói đã sẵn sàng sau {elapsed:.1f}s ({self.precision.upper()} · {self.threads} luồng · {total_v} giọng)",
                    level="INFO",
                    source="server",
                )
            if self.settings.get("warmup_on_start", True):
                self._warmup()
        except Exception as exc:
            self.engine_state = "error"
            self.engine_error = str(exc)
            self._engine_ready.set()
            if log_store is not None:
                log_store.append(f"Lỗi khởi tạo động cơ ONNX: {exc}", level="ERROR", source="server")

    def _ensure_engine_ready(self, timeout: float = 180.0) -> None:
        if self.engine is not None:
            return
        if not self._engine_ready.wait(timeout=timeout):
            raise RuntimeError("Động cơ giọng nói khởi động quá lâu — vui lòng kiểm tra Nhật ký.")
        if self.engine is None:
            raise RuntimeError(f"Động cơ giọng nói chưa sẵn sàng: {self.engine_error or 'Lỗi khởi tạo không xác định'}")

    def _has_local_onnx(self, precision: str) -> bool:
        sub = "onnx_int8" if precision == "int8" else "onnx_update"
        hf_root = Path(os.environ.get("HF_HUB_CACHE") or (BASE_DIR / "models" / "hf_cache"))
        v3_snaps = hf_root / "models--pnnbao-ump--VieNeu-TTS-v3-Turbo" / "snapshots"
        codec_snaps = hf_root / "models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX" / "snapshots"
        has_v3 = v3_snaps.exists() and any(
            all((s / sub / fn).exists() for fn in _REQUIRED_ONNX_GRAPH_FILES)
            for s in v3_snaps.iterdir()
            if s.is_dir()
        )
        has_codec = codec_snaps.exists() and any(
            (s / "moss_audio_tokenizer_decode_full.onnx").exists()
            and (s / "moss_audio_tokenizer_decode_shared.data").exists()
            for s in codec_snaps.iterdir()
            if s.is_dir()
        )
        return has_v3 and has_codec

    def _has_local_enroll_onnx(self) -> bool:
        hf_root = Path(os.environ.get("HF_HUB_CACHE") or (BASE_DIR / "models" / "hf_cache"))
        v3_snaps = hf_root / "models--pnnbao-ump--VieNeu-TTS-v3-Turbo" / "snapshots"
        codec_snaps = hf_root / "models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX" / "snapshots"
        has_spk = v3_snaps.exists() and any((s / "speaker_encoder.onnx").exists() for s in v3_snaps.iterdir() if s.is_dir())
        has_enc = codec_snaps.exists() and any((s / "moss_audio_tokenizer_encode.onnx").exists() for s in codec_snaps.iterdir() if s.is_dir())
        return has_spk and has_enc

    def _prefetch_onnx_weights(self, precision: str) -> None:
        """Download ONNX weights to local cache while keeping the active engine intact on failure."""
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            return
        sub = "onnx_int8" if precision == "int8" else "onnx_update"
        repo = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
        for fn in _REQUIRED_ONNX_GRAPH_FILES:
            hf_hub_download(repo, fn, repo_type="model", subfolder=sub)

    def _init_engine(self, precision: str) -> None:
        _sync_hf_cache_env()

        prec = "int8" if str(precision).lower() == "int8" else "fp32"
        has_local = self._has_local_onnx(prec)
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        prev_prec = self.precision if self.engine is not None else None

        # Skip 15+ HF Hub ETag network checks when weights exist locally;
        # when missing (e.g. first switch INT8 -> FP32), explicitly unlock online mode in huggingface_hub!
        if has_local:
            _set_hf_offline(True)
        else:
            _set_hf_offline(False)
            try:
                from log_buffer import store as log_store

                log_store.append(
                    f"Chưa có sẵn bộ trọng số {prec.upper()} trên máy — đang tự động tải từ Hugging Face vào models/hf_cache...",
                    level="INFO",
                    source="model",
                )
            except Exception:
                pass
            if prev_prec is not None:
                try:
                    self._prefetch_onnx_weights(prec)
                    has_local = self._has_local_onnx(prec)
                    if has_local:
                        _set_hf_offline(True)
                except Exception:
                    _set_hf_offline(prev_offline == "1")
                    raise

        threads = _resolve_threads(self.settings.get("threads", "auto"))
        released_old = False
        # Release old ONNX sessions BEFORE allocating new ones once target weights are local (avoids 2x peak RAM spike)
        if prev_prec is not None and has_local:
            self.engine = None
            self.preset_obj_cache.clear()
            gc.collect()
            released_old = True

        try:
            from vieneu import Vieneu

            eng = Vieneu(precision=prec, threads=threads)
        except Exception:
            if released_old and prev_prec is not None:
                try:
                    _set_hf_offline(self._has_local_onnx(prev_prec))
                    from vieneu import Vieneu

                    self.engine = Vieneu(precision=prev_prec, threads=self.threads)
                except Exception:
                    pass
            raise
        finally:
            _set_hf_offline(prev_offline == "1")

        raw_voices = eng.list_preset_voices() if hasattr(eng, "list_preset_voices") else []
        raw_preset_map = getattr(eng, "_preset_voices", {}) or {}
        parsed: list[dict[str, Any]] = []
        for item in raw_voices:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                lbl, vid = str(item[0]), str(item[1])
            else:
                lbl, vid = str(item), str(item)
            raw_entry = raw_preset_map.get(vid, {}) if isinstance(raw_preset_map, dict) else {}
            meta = _classify_voice_metadata(
                vid,
                vid,
                raw_gender=raw_entry.get("gender", ""),
                raw_region=raw_entry.get("region", ""),
                raw_desc=raw_entry.get("description", lbl),
                vtype="preset",
            )
            parsed.append({
                "id": vid,
                "name": vid,
                "label": f"{vid} — {meta['gender_label']} · {meta['region']} · {meta['style']}",
                "type": "preset",
                "featured": raw_entry.get("featured") is not None,
                **meta,
            })

        old_eng = self.engine
        self.engine = eng
        self.precision = prec
        self.threads = threads
        self.sample_rate = int(getattr(eng, "sample_rate", 48000))
        self.preset_voices = parsed
        self.preset_id_set = {v["id"] for v in parsed}
        self.preset_obj_cache = {}
        if old_eng is not None:
            del old_eng
            gc.collect()

        if self.default_voice not in self.preset_id_set and self.default_voice not in self.custom_voices:
            if "Mai Anh" in self.preset_id_set:
                self.default_voice = "Mai Anh"
            elif parsed:
                self.default_voice = parsed[0]["id"]

    def _warmup(self) -> None:
        # Non-blocking background warmup: skip if a real user request already holds the engine lock
        if not self._lock.acquire(blocking=False):
            return
        try:
            if self.engine is None:
                return
            v_obj = self._resolve_voice_obj(self.default_voice)
            _ = self.engine.infer(
                "Xin chào.",
                voice=v_obj,
                temperature=0.7,
                apply_watermark=False,
            )
        except Exception:
            pass
        finally:
            self._lock.release()

    def _load_voice_packs_from_disk(self) -> None:
        """Auto-load external voices_v3_turbo.json voice packs dropped in voice_packs/."""
        self.pack_voices = {}
        if not VOICE_PACKS_DIR.exists():
            return
        for pack_path in sorted(VOICE_PACKS_DIR.glob("*.json")):
            try:
                data = json.loads(pack_path.read_text(encoding="utf-8"))
                presets = data.get("presets", data) if isinstance(data, dict) else {}
                if not isinstance(presets, dict):
                    continue
                for raw_name, entry in presets.items():
                    if not isinstance(entry, dict):
                        continue
                    emb = entry.get("speaker_emb")
                    if not emb or len(emb) != 192:
                        continue
                    codes_raw = entry.get("codes")
                    codes_arr = (
                        _strip_encoder_pad_frame(np.asarray(codes_raw, dtype=np.int64))
                        if codes_raw is not None and len(codes_raw) > 0
                        else None
                    )
                    vid = str(raw_name).strip()
                    display = vid.replace("__excited", " (Hào hứng)").replace("__calm", " (Điềm tĩnh)")
                    desc = str(entry.get("description") or "").strip()
                    meta = _classify_voice_metadata(
                        vid,
                        display,
                        raw_gender=str(entry.get("gender") or ""),
                        raw_region=str(entry.get("region") or ""),
                        raw_desc=desc,
                        vtype="pack",
                    )
                    self.pack_voices[vid] = {
                        "id": vid,
                        "name": display,
                        "label": f"{display} — {meta['gender_label']} · {meta['region']} · {meta['style']}",
                        "pack": pack_path.stem,
                        "speaker_emb": np.asarray(emb, dtype=np.float32),
                        "codes": codes_arr,
                        **meta,
                    }
            except Exception:
                continue

    def _load_custom_voices_from_disk(self) -> None:
        self.custom_voices = {}
        for meta_path in sorted(CUSTOM_VOICES_DIR.glob("*.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                vid = meta["id"]
                npz_path = CUSTOM_VOICES_DIR / f"{vid}.npz"
                if not npz_path.exists():
                    continue
                with np.load(npz_path) as z:
                    emb = z["speaker_emb"].astype(np.float32) if "speaker_emb" in z else None
                    codes = z["codes"].astype(np.int64) if "codes" in z and z["codes"].size > 0 else None
                kind = meta.get("kind", "clone")
                prefix = "[Trộn]" if kind == "blend" else "[Clone]"
                desc = meta.get("description", "Giọng clone tùy chỉnh")
                cname = meta.get("name", vid)
                lbl = f"{prefix} {cname}" + (f" ({desc})" if kind == "blend" and desc else "")
                cmeta = _classify_voice_metadata(vid, cname, raw_desc=desc, vtype="custom")
                self.custom_voices[vid] = {
                    "id": vid,
                    "name": cname,
                    "label": lbl,
                    "speaker_emb": emb,
                    "codes": codes,
                    **cmeta,
                }
            except Exception:
                continue

    def list_all_voices(self) -> list[dict[str, Any]]:
        custom_list = [
            {
                "id": v["id"],
                "name": v["name"],
                "label": v["label"],
                "type": "custom",
                "gender": v.get("gender", "other"),
                "gender_label": v.get("gender_label", "Tùy chỉnh"),
                "region": v.get("region", "Phổ thông"),
                "style": v.get("style", "Clone / Trộn"),
                "traits": v.get("traits", ["Clone / Trộn"]),
                "description": v.get("description", ""),
            }
            for v in self.custom_voices.values()
        ]
        pack_list = [
            {
                "id": v["id"],
                "name": v["name"],
                "label": v["label"],
                "type": "pack",
                "gender": v.get("gender", "other"),
                "gender_label": v.get("gender_label", "Tùy chỉnh"),
                "region": v.get("region", "Phổ thông"),
                "style": v.get("style", "Tự nhiên"),
                "traits": v.get("traits", ["Tự nhiên"]),
                "description": v.get("description", ""),
            }
            for v in self.pack_voices.values()
        ]
        return custom_list + self.preset_voices + pack_list

    def get_voice_preview_mp3(self, voice_id: str, custom_text: str | None = None) -> tuple[bytes, bool]:
        """Generate or return cached 24 kHz MP3 preview sample for quick voice auditioning."""
        resolved = self._resolve_voice_id(voice_id)
        text = (custom_text or "").strip() or DEFAULT_PREVIEW_TEXT
        key = hashlib.sha256(f"prev|{self.precision}|{resolved}|{text}".encode("utf-8")).hexdigest()[:24]
        prev_path = PREVIEWS_DIR / f"{key}.mp3"
        if prev_path.exists():
            return prev_path.read_bytes(), True

        audio, _ = self.synthesize(
            text,
            voice=resolved,
            temperature=0.65,
            speed=1.0,
            pitch=0.0,
            clean_markdown=True,
            normalize=True,
            use_cache=False,
        )
        mp3_bytes, _mt, _sr = encode_audio(audio, self.sample_rate, target_sr=24000, fmt="mp3")
        try:
            prev_path.write_bytes(mp3_bytes)
        except OSError:
            pass
        return mp3_bytes, False

    def _resolve_voice_id(self, voice: str | None) -> str:
        if not voice:
            return self.default_voice
        v = voice.strip()
        if v in self.custom_voices or v in self.preset_id_set or v in self.pack_voices:
            return v
        vl = v.lower()
        for cid, cv in self.custom_voices.items():
            if cid.lower() == vl or cv["name"].lower() == vl:
                return cid
        for pid in self.preset_id_set:
            if pid.lower() == vl:
                return pid
        for pk_id, pv in self.pack_voices.items():
            if pk_id.lower() == vl or pv["name"].lower() == vl:
                return pk_id
        return self.default_voice

    def _resolve_voice_obj(self, voice_id: str) -> Any:
        if voice_id in self.custom_voices:
            cv = self.custom_voices[voice_id]
            return {
                "speaker_emb": cv["speaker_emb"],
                "codes": cv["codes"],
                "style": "tu_nhien",
            }
        if voice_id in self.pack_voices:
            pv = self.pack_voices[voice_id]
            return {
                "speaker_emb": pv["speaker_emb"],
                "codes": pv["codes"],
                "style": "tu_nhien",
            }
        if voice_id not in self.preset_obj_cache:
            self._ensure_engine_ready()
            self.preset_obj_cache[voice_id] = (
                self.engine.get_preset_voice(voice_id)
                if hasattr(self.engine, "get_preset_voice")
                else voice_id
            )
        return self.preset_obj_cache[voice_id]

    # ---------- Full-Audio Reference Loader & Multi-Segment Enrollment ----------
    @staticmethod
    def _load_reference_audio_mono(ref_audio_path: str | Path) -> tuple[np.ndarray, int]:
        """Decode any-length reference audio to mono float32 without double-buffering full stereo RAM."""
        path = Path(ref_audio_path)

        def _read_sf_stream(src: Path) -> tuple[np.ndarray, int]:
            with sf.SoundFile(str(src), "r") as f:
                sr = int(f.samplerate)
                chunks: list[np.ndarray] = []
                block = max(sr * 10, 16000)
                while True:
                    data = f.read(block, dtype="float32", always_2d=True)
                    if data.size == 0:
                        break
                    chunks.append(data.mean(axis=1, dtype=np.float32))
            if not chunks:
                raise ValueError("File ghi âm mẫu không có dữ liệu âm thanh.")
            return np.concatenate(chunks).astype(np.float32, copy=False), sr

        try:
            return _read_sf_stream(path)
        except Exception as sf_err:
            # Fallback to ffmpeg if available on PATH (handles M4A / AAC / MP4 / WebM / Opus)
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav:
                    tmp_wav_path = Path(tmp_wav.name)
                try:
                    proc = subprocess.run(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-i",
                            str(path),
                            "-ac",
                            "1",
                            "-ar",
                            "44100",
                            "-f",
                            "wav",
                            str(tmp_wav_path),
                        ],
                        capture_output=True,
                        timeout=120,
                    )
                    if proc.returncode == 0 and tmp_wav_path.exists():
                        return _read_sf_stream(tmp_wav_path)
                finally:
                    tmp_wav_path.unlink(missing_ok=True)
            raise ValueError(
                f"Không đọc được file âm thanh ({path.suffix or 'unknown'}). "
                "Hãy dùng giao diện Web (tự chuyển đổi mọi định dạng) hoặc WAV/MP3/OGG/FLAC. "
                f"Chi tiết: {sf_err}"
            ) from sf_err

    def enroll_custom_voice(
        self,
        name: str,
        ref_audio_path: str | Path,
        *,
        original_filename: str | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Enroll a voice using the ENTIRE recording (supports 3s to 10+ min files).

        - Extracts speaker embedding across ALL active speech segments (full-file timbre centroid).
        - Analyzes prosody (nhấn nhá) across the entire recording to pick the most expressive
          <= 8s continuous reference phrase for VieNeu v3 Turbo's ref_codes prompt.
        """
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tên giọng clone không được để trống.")
        vid = _slugify(clean_name)
        src_path = Path(ref_audio_path)

        def _report(cur: int, tot: int, msg: str) -> None:
            if progress_cb:
                progress_cb(cur, tot, msg)

        _report(5, 100, "Đang đọc và giải mã toàn bộ file âm thanh...")
        wav, sr = self._load_reference_audio_mono(src_path)
        total_dur_sec = len(wav) / float(sr) if sr > 0 else 0.0
        if total_dur_sec < 0.8:
            raise ValueError("File ghi âm mẫu quá ngắn (< 1 giây). Hãy dùng đoạn ghi âm từ 3 giây trở lên.")

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy quá trình clone giọng.")

        _report(
            12,
            100,
            f"Đã đọc xong {total_dur_sec:.1f} giây — đang tách các đoạn giọng nói trong toàn bộ file...",
        )
        chunks = split_active_speech_chunks(wav, sr, chunk_sec=10.0, min_chunk_sec=2.0, max_chunks=24)
        if not chunks:
            chunks = [wav[: min(len(wav), int(sr * 10.0))]]
        n_chunks = len(chunks)

        self._ensure_engine_ready()
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        _set_hf_offline(self._has_local_enroll_onnx())

        speaker_emb: np.ndarray | None = None
        ref_codes: np.ndarray | None = None
        try:
            inner = getattr(self.engine, "engine", None)
            can_multi_chunk = (
                inner is not None
                and hasattr(inner, "_ensure_speaker_encoder")
                and hasattr(inner, "_encode_ref_wav")
            )

            if can_multi_chunk:
                with self._lock:
                    denoiser = getattr(inner, "denoiser", None)
                    spk_enc = inner._ensure_speaker_encoder() if getattr(inner, "use_speaker_embedding", True) else None

                    chunk_embs: list[np.ndarray] = []
                    chunk_weights: list[float] = []
                    denoised_chunks: list[tuple[np.ndarray, int, float]] = []

                    for idx, ch in enumerate(chunks, start=1):
                        if cancel_event and cancel_event.is_set():
                            raise InterruptedError("Đã hủy quá trình clone giọng.")
                        pct = 15 + int(round((idx - 1) / max(n_chunks, 1) * 58))
                        _report(
                            pct,
                            100,
                            f"Đang phân tích giọng & nhấn nhá đoạn {idx}/{n_chunks} (toàn bộ {total_dur_sec:.0f}s)...",
                        )
                        if denoiser is not None:
                            clean_ch = denoiser.denoise(ch, sr)
                            ch_sr = 44100
                        else:
                            clean_ch = ch
                            ch_sr = sr

                        if spk_enc is not None:
                            emb = np.asarray(spk_enc.embed(clean_ch, ch_sr), dtype=np.float32).reshape(-1)
                            chunk_embs.append(emb)
                            chunk_weights.append(max(len(clean_ch) / float(ch_sr), 0.5))

                        prosody_sc = score_prosody_expressiveness(clean_ch, ch_sr)
                        denoised_chunks.append((clean_ch, ch_sr, prosody_sc))

                    # Aggregate speaker_emb across 100% of analyzed chunks with outlier rejection
                    if chunk_embs:
                        norms = np.array([float(np.linalg.norm(e)) + 1e-8 for e in chunk_embs], dtype=np.float32)
                        unit_embs = np.stack([e / n for e, n in zip(chunk_embs, norms)], axis=0)
                        weights = np.array(chunk_weights, dtype=np.float32)

                        raw_mean = np.average(unit_embs, axis=0, weights=weights)
                        raw_mean = raw_mean / (float(np.linalg.norm(raw_mean)) + 1e-8)

                        sims = unit_embs @ raw_mean
                        keep_mask = sims >= 0.65 if len(sims) >= 3 else np.ones(len(sims), dtype=bool)
                        if not np.any(keep_mask):
                            keep_mask = np.ones(len(sims), dtype=bool)

                        centroid = np.average(unit_embs[keep_mask], axis=0, weights=weights[keep_mask])
                        centroid = centroid / (float(np.linalg.norm(centroid)) + 1e-8)
                        target_norm = float(np.median(norms[keep_mask]))
                        speaker_emb = (centroid * target_norm).astype(np.float32)
                    else:
                        sims = np.ones(len(denoised_chunks), dtype=np.float32)

                    # Pick the most expressive & voice-faithful <= 8s reference clip for ref_codes (nhấn nhá)
                    _report(78, 100, "Đang mã hóa đặc trưng nhấn nhá (prosody) tốt nhất từ toàn bộ file...")
                    best_idx = 0
                    best_combined = -1.0
                    for idx, (_cwav, _csr, p_sc) in enumerate(denoised_chunks):
                        sim_bonus = float(max(sims[idx], 0.0)) if idx < len(sims) else 1.0
                        combined = p_sc * (0.5 + 0.5 * sim_bonus)
                        if combined > best_combined:
                            best_combined = combined
                            best_idx = idx

                    best_wav, best_sr, _ = denoised_chunks[best_idx]
                    best_ref_wav = extract_best_prosody_window(best_wav, best_sr, max_sec=8.0)
                    ref_codes = inner._encode_ref_wav(best_ref_wav, best_sr)

                    # Release one-shot enrollment ONNX sessions (~600-700 MB RAM) once vectors are saved
                    if hasattr(inner, "speaker_encoder"):
                        inner.speaker_encoder = None
                    if hasattr(inner, "_sess_codec_enc"):
                        inner._sess_codec_enc = None
            else:
                # Fallback path for non-ONNX engines: feed best 8s highlight WAV to _enroll_reference
                _report(40, 100, "Đang trích xuất đặc trưng giọng nói...")
                best_chunk = max(chunks, key=lambda c: score_prosody_expressiveness(c, sr))
                best_clip = extract_best_prosody_window(best_chunk, sr, max_sec=8.0)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_ref:
                    tmp_ref_path = Path(tmp_ref.name)
                try:
                    sf.write(str(tmp_ref_path), best_clip, sr, subtype="PCM_16")
                    with self._lock:
                        speaker_emb, ref_codes = self.engine._enroll_reference(
                            str(tmp_ref_path), denoise=True, use_ref_codes=True
                        )
                finally:
                    tmp_ref_path.unlink(missing_ok=True)

            import gc
            gc.collect()
        finally:
            _set_hf_offline(prev_offline == "1")

        if speaker_emb is None:
            raise RuntimeError("Không thể trích xuất vector giọng nói từ file mẫu.")

        _report(88, 100, "Đang lưu dữ liệu giọng Clone vào máy...")
        npz_path = CUSTOM_VOICES_DIR / f"{vid}.npz"
        meta_path = CUSTOM_VOICES_DIR / f"{vid}.json"
        np.savez_compressed(
            npz_path,
            speaker_emb=np.asarray(speaker_emb, dtype=np.float32),
            codes=np.asarray(ref_codes, dtype=np.int64) if ref_codes is not None else np.array([], dtype=np.int64),
        )
        desc = f"Clone toàn bộ {total_dur_sec:.1f}s ({n_chunks} đoạn)"
        meta = {
            "id": vid,
            "name": clean_name,
            "description": desc,
            "duration_sec": round(total_dur_sec, 1),
            "chunks_analyzed": n_chunks,
            "created_at": int(time.time()),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        cmeta = _classify_voice_metadata(vid, clean_name, raw_desc=desc, vtype="custom")
        self.custom_voices[vid] = {
            "id": vid,
            "name": clean_name,
            "label": f"[Clone] {clean_name}",
            "speaker_emb": np.asarray(speaker_emb, dtype=np.float32),
            "codes": np.asarray(ref_codes, dtype=np.int64) if ref_codes is not None else None,
            **cmeta,
        }
        _report(100, 100, "Hoàn tất!")
        return {
            "id": vid,
            "name": clean_name,
            "label": self.custom_voices[vid]["label"],
            "description": desc,
            "duration_sec": round(total_dur_sec, 1),
            "chunks_analyzed": n_chunks,
        }

    def blend_voices(self, name: str, voice_a: str, voice_b: str, weight_a: float = 0.5) -> dict[str, Any]:
        """Create and save a new hybrid voice by blending two existing speaker embeddings."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tên giọng trộn không được để trống.")
        id_a = self._resolve_voice_id(voice_a)
        id_b = self._resolve_voice_id(voice_b)
        if id_a == id_b:
            raise ValueError("Hãy chọn 2 giọng khác nhau để trộn.")

        w = float(np.clip(weight_a, 0.05, 0.95))
        obj_a = self._resolve_voice_obj(id_a)
        obj_b = self._resolve_voice_obj(id_b)
        emb_a = np.asarray(obj_a["speaker_emb"], dtype=np.float32).reshape(-1)
        emb_b = np.asarray(obj_b["speaker_emb"], dtype=np.float32).reshape(-1)

        norm_a = float(np.linalg.norm(emb_a)) + 1e-8
        norm_b = float(np.linalg.norm(emb_b)) + 1e-8
        unit_blend = (w * (emb_a / norm_a)) + ((1.0 - w) * (emb_b / norm_b))
        unit_norm = float(np.linalg.norm(unit_blend)) + 1e-8
        target_norm = (w * norm_a) + ((1.0 - w) * norm_b)
        blended_emb = ((unit_blend / unit_norm) * target_norm).astype(np.float32)

        vid = _slugify(clean_name)
        desc = f"Trộn {int(round(w * 100))}% {id_a} + {int(round((1.0 - w) * 100))}% {id_b}"
        npz_path = CUSTOM_VOICES_DIR / f"{vid}.npz"
        meta_path = CUSTOM_VOICES_DIR / f"{vid}.json"

        # Leave ref_codes empty so the blended x-vector speaker embedding drives the voice timbre
        np.savez_compressed(
            npz_path,
            speaker_emb=blended_emb,
            codes=np.array([], dtype=np.int64),
        )
        meta = {
            "id": vid,
            "name": clean_name,
            "description": desc,
            "kind": "blend",
            "created_at": int(time.time()),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        label = f"[Trộn] {clean_name} ({int(round(w * 100))}% {id_a} + {int(round((1.0 - w) * 100))}% {id_b})"
        cmeta = _classify_voice_metadata(vid, clean_name, raw_desc=desc, vtype="custom")
        self.custom_voices[vid] = {
            "id": vid,
            "name": clean_name,
            "label": label,
            "speaker_emb": blended_emb,
            "codes": None,
            **cmeta,
        }
        return {"id": vid, "name": clean_name, "label": label, "description": desc}

    def delete_custom_voice(self, voice_id: str) -> bool:
        if voice_id not in self.custom_voices:
            return False
        self.custom_voices.pop(voice_id, None)
        (CUSTOM_VOICES_DIR / f"{voice_id}.npz").unlink(missing_ok=True)
        (CUSTOM_VOICES_DIR / f"{voice_id}.json").unlink(missing_ok=True)
        if self.default_voice == voice_id and self.preset_voices:
            self.default_voice = self.preset_voices[0]["id"]
        return True

    def switch_precision(self, precision: str) -> dict[str, Any]:
        self._ensure_engine_ready()
        prec = "int8" if precision.lower() == "int8" else "fp32"
        if prec == self.precision:
            return {
                "precision": self.precision,
                "reloaded": False,
                "reload_sec": 0.0,
                "downloaded": False,
            }
        was_cached = self._has_local_onnx(prec)
        t0 = time.perf_counter()
        self.is_switching_precision = True
        try:
            with self._lock:
                self._init_engine(prec)
            self.settings["precision"] = prec
            save_settings(self.settings)
        finally:
            self.is_switching_precision = False
        return {
            "precision": self.precision,
            "reloaded": True,
            "reload_sec": round(time.perf_counter() - t0, 2),
            "downloaded": not was_cached,
        }

    def update_dictionary(self, mapping: dict[str, str]) -> dict[str, str]:
        self.dictionary = save_dictionary(mapping)
        return self.dictionary

    def _make_cache_key(
        self,
        cleaned_text: str,
        voice_id: str,
        temperature: float,
        use_ref_codes: bool,
        math_mode: bool,
    ) -> str:
        dict_sig = json.dumps(self.dictionary, sort_keys=True, ensure_ascii=False)
        raw = f"v3|{self.precision}|{voice_id}|{temperature:.2f}|{int(use_ref_codes)}|{int(math_mode)}|{dict_sig}|{cleaned_text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _prepare_text(self, text: str, clean_markdown: bool | None) -> str:
        do_clean = self.settings.get("clean_markdown", True) if clean_markdown is None else clean_markdown
        cleaned = clean_text_for_tts(text, strip_markdown=do_clean)
        if not cleaned:
            raise ValueError("Văn bản đầu vào trống sau khi làm sạch ký tự rác.")
        return cleaned

    def _postprocess(
        self,
        audio: np.ndarray,
        *,
        speed: float,
        pitch: float = 0.0,
        do_normalize: bool,
    ) -> np.ndarray:
        out = apply_speed_and_pitch(audio, speed=speed, pitch_semitones=pitch, sr=self.sample_rate)
        if do_normalize:
            out = normalize_loudness(out)
        return out

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        temperature: float | None = None,
        speed: float | None = None,
        pitch: float | None = None,
        use_ref_codes: bool | None = None,
        clean_markdown: bool | None = None,
        math_mode: bool | None = None,
        normalize: bool | None = None,
        use_cache: bool | None = None,
        ref_audio_path: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        cleaned = self._prepare_text(text, clean_markdown)
        voice_id = self._resolve_voice_id(voice)
        temp = float(self.settings.get("default_temperature", 0.7) if temperature is None else temperature)
        spd = float(self.settings.get("default_speed", 1.0) if speed is None else speed)
        pit = float(0.0 if pitch is None else pitch)
        ref_flag = bool(self.settings.get("use_ref_codes", True) if use_ref_codes is None else use_ref_codes)
        m_mode = bool(self.settings.get("math_mode", False) if math_mode is None else math_mode)
        do_norm = bool(self.settings.get("normalize_loudness", True) if normalize is None else normalize)
        cache_ok = bool(self.settings.get("cache_enabled", True) if use_cache is None else use_cache)
        watermark = bool(self.settings.get("apply_watermark", False))

        ckey = None
        if cache_ok and not ref_audio_path:
            ckey = self._make_cache_key(cleaned, voice_id, temp, ref_flag, m_mode)
            cached = self.cache.get(ckey)
            if cached is not None:
                t_post = time.perf_counter()
                out = self._postprocess(cached, speed=spd, pitch=pit, do_normalize=do_norm)
                post_sec = time.perf_counter() - t_post
                dur = len(out) / float(self.sample_rate)
                return out, {
                    "voice": voice_id,
                    "precision": self.precision,
                    "cache": "HIT",
                    "gen_sec": max(post_sec, 0.002),
                    "dur_sec": dur,
                    "rtf": 0.0,
                }

        self._ensure_engine_ready()
        t0 = time.perf_counter()
        with self._lock:
            if ref_audio_path:
                raw_audio = self.engine.infer(
                    cleaned,
                    ref_audio=ref_audio_path,
                    temperature=temp,
                    use_ref_codes=ref_flag,
                    apply_watermark=watermark,
                    text_overrides=self.dictionary or None,
                    math_mode=m_mode,
                )
                voice_tag = "cloned_temp"
            else:
                v_obj = self._resolve_voice_obj(voice_id)
                use_rc = ref_flag and (v_obj.get("codes") is not None if isinstance(v_obj, dict) else True)
                raw_audio = self.engine.infer(
                    cleaned,
                    voice=v_obj,
                    temperature=temp,
                    use_ref_codes=use_rc,
                    apply_watermark=watermark,
                    text_overrides=self.dictionary or None,
                    math_mode=m_mode,
                )
                voice_tag = voice_id

        raw_audio = np.asarray(raw_audio, dtype=np.float32).reshape(-1)
        if ckey is not None and len(raw_audio) > 0:
            self.cache.put(ckey, raw_audio)

        out = self._postprocess(raw_audio, speed=spd, pitch=pit, do_normalize=do_norm)
        gen_sec = time.perf_counter() - t0
        dur = len(out) / float(self.sample_rate) if len(out) > 0 else 0.0

        return out, {
            "voice": voice_tag,
            "precision": self.precision,
            "cache": "MISS",
            "gen_sec": gen_sec,
            "dur_sec": dur,
            "rtf": (gen_sec / dur) if dur > 0 else 0.0,
        }

    def stream_pcm(
        self,
        text: str,
        *,
        voice: str | None = None,
        temperature: float | None = None,
        speed: float | None = None,
        pitch: float | None = None,
        use_ref_codes: bool | None = None,
        clean_markdown: bool | None = None,
        math_mode: bool | None = None,
        normalize: bool | None = None,
        use_cache: bool | None = None,
        target_sr: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[Generator[bytes, None, None], dict[str, Any]]:
        cleaned = self._prepare_text(text, clean_markdown)
        voice_id = self._resolve_voice_id(voice)
        temp = float(self.settings.get("default_temperature", 0.7) if temperature is None else temperature)
        spd = float(self.settings.get("default_speed", 1.0) if speed is None else speed)
        pit = float(0.0 if pitch is None else pitch)
        ref_flag = bool(self.settings.get("use_ref_codes", True) if use_ref_codes is None else use_ref_codes)
        m_mode = bool(self.settings.get("math_mode", False) if math_mode is None else math_mode)
        do_norm = bool(self.settings.get("normalize_loudness", True) if normalize is None else normalize)
        cache_ok = bool(self.settings.get("cache_enabled", True) if use_cache is None else use_cache)
        out_sr = int(target_sr or self.settings.get("output_sample_rate", 48000))
        if out_sr not in (24000, 48000):
            out_sr = self.sample_rate

        ckey = self._make_cache_key(cleaned, voice_id, temp, ref_flag, m_mode) if cache_ok else None
        cached = self.cache.get(ckey) if ckey else None

        meta = {
            "voice": voice_id,
            "precision": self.precision,
            "sample_rate": out_sr,
            "cache": "HIT" if cached is not None else "MISS",
        }

        if cached is not None:
            def _cached_gen() -> Generator[bytes, None, None]:
                arr = self._postprocess(cached, speed=spd, pitch=pit, do_normalize=do_norm)
                if out_sr != self.sample_rate:
                    import soxr

                    arr = soxr.resample(arr, self.sample_rate, out_sr, quality="HQ").astype(np.float32)
                pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype("<i2")
                step = out_sr // 4
                for i in range(0, len(pcm16), step):
                    if cancel_event and cancel_event.is_set():
                        return
                    yield pcm16[i : i + step].tobytes()
            return _cached_gen(), meta

        self._ensure_engine_ready()
        v_obj = self._resolve_voice_obj(voice_id)
        use_rc = ref_flag and (v_obj.get("codes") is not None if isinstance(v_obj, dict) else True)
        watermark = bool(self.settings.get("apply_watermark", False))

        def _live_gen() -> Generator[bytes, None, None]:
            collected_48k: list[np.ndarray] = []
            aborted = False
            soxr_mod = None
            if out_sr != self.sample_rate:
                import soxr as soxr_mod
            with self._lock:
                for chunk in self.engine.infer_stream(
                    cleaned,
                    voice=v_obj,
                    temperature=temp,
                    use_ref_codes=use_rc,
                    apply_watermark=watermark,
                    text_overrides=self.dictionary or None,
                    math_mode=m_mode,
                ):
                    if cancel_event and cancel_event.is_set():
                        aborted = True
                        break
                    if chunk is None or len(chunk) == 0:
                        continue
                    arr48 = np.asarray(chunk, dtype=np.float32).reshape(-1)
                    if ckey is not None:
                        collected_48k.append(arr48)
                    arr_proc = (
                        apply_speed_and_pitch(arr48, speed=spd, pitch_semitones=pit, sr=self.sample_rate)
                        if (abs(spd - 1.0) >= 0.01 or abs(pit) >= 0.05)
                        else arr48
                    )
                    arr_out = (
                        soxr_mod.resample(arr_proc, self.sample_rate, out_sr, quality="HQ").astype(np.float32)
                        if soxr_mod is not None
                        else arr_proc
                    )
                    pcm16 = np.clip(arr_out * 32767.0, -32768, 32767).astype("<i2")
                    yield pcm16.tobytes()

            if not aborted and ckey is not None and collected_48k:
                self.cache.put(ckey, self._concat_and_free(collected_48k))
            collected_48k.clear()

        return _live_gen(), meta

    @staticmethod
    def _concat_and_free(pieces: list[np.ndarray]) -> np.ndarray:
        """Concatenate float32 audio chunks into one pre-allocated buffer while releasing inputs."""
        total_len = sum(len(p) for p in pieces)
        out = np.empty(total_len, dtype=np.float32)
        pos = 0
        for idx in range(len(pieces)):
            p = pieces[idx]
            n = len(p)
            if n:
                out[pos : pos + n] = p
                pos += n
            pieces[idx] = None  # type: ignore[assignment]
        pieces.clear()
        return out

    def synthesize_srt(
        self,
        srt_content: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        temperature: float = 0.7,
        auto_fit: bool = True,
        max_fit_speed: float = 1.35,
        normalize: bool = True,
        clean_markdown: bool = True,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        cues = parse_srt(srt_content)
        if not cues:
            raise ValueError("File .srt không hợp lệ hoặc không có dòng phụ đề nào.")

        sr = self.sample_rate
        total = len(cues)
        placed: list[tuple[int, np.ndarray]] = []
        fitted_count = 0

        for idx, cue in enumerate(cues, start=1):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy tác vụ đọc .srt.")
            if progress_cb:
                progress_cb(idx - 1, total, f"Đang đọc phụ đề {idx}/{total}: {cue.text[:60]}")

            audio, _ = self.synthesize(
                cue.text,
                voice=voice,
                temperature=temperature,
                speed=speed,
                clean_markdown=clean_markdown,
                normalize=normalize,
                use_cache=True,
            )
            if len(audio) == 0:
                continue

            # Available slot before next cue starts (or cue end_ms for final cue)
            next_start_ms = cues[idx].start_ms if idx < total else max(cue.end_ms, cue.start_ms + int(len(audio) / sr * 1000))
            slot_ms = max(cue.end_ms - cue.start_ms, 300)
            max_window_ms = max(slot_ms, next_start_ms - cue.start_ms - 40) if idx < total else slot_ms
            actual_ms = (len(audio) / float(sr)) * 1000.0

            if auto_fit and actual_ms > max_window_ms and max_window_ms > 250:
                needed_rate = actual_ms / max_window_ms
                fit_rate = min(needed_rate, max(1.0, float(max_fit_speed)))
                if fit_rate > 1.03:
                    audio = apply_speed(audio, fit_rate)
                    fitted_count += 1

            audio = apply_edge_fade(audio, sr, fade_ms=5.0)
            start_sample = int(cue.start_ms * sr / 1000.0)
            placed.append((start_sample, audio))

            if progress_cb:
                progress_cb(idx, total, f"Xong phụ đề {idx}/{total}")

        if not placed:
            raise ValueError("Không tạo được âm thanh nào từ file .srt.")

        # Assemble exact timeline buffer (avoid overlapping by advancing cursor slightly if still too long)
        final_len = max(
            int(cues[-1].end_ms * sr / 1000.0),
            max(s + len(a) for s, a in placed),
        )
        timeline = np.zeros(final_len + int(sr * 0.2), dtype=np.float32)
        cursor = 0
        for idx in range(len(placed)):
            start_s, clip = placed[idx]
            pos = max(start_s, cursor)
            end_pos = pos + len(clip)
            if end_pos > len(timeline):
                extra = np.zeros(end_pos - len(timeline) + int(sr * 0.2), dtype=np.float32)
                timeline = np.concatenate([timeline, extra])
            timeline[pos:end_pos] += clip
            cursor = end_pos + int(sr * 0.02)
            placed[idx] = None  # type: ignore[assignment]
        placed.clear()

        np.clip(timeline, -1.0, 1.0, out=timeline)
        return timeline, {
            "cues": total,
            "auto_fitted": fitted_count,
            "dur_sec": len(timeline) / float(sr),
        }

    def synthesize_dialogue(
        self,
        script: str,
        *,
        default_voice: str | None = None,
        speed: float = 1.0,
        temperature: float = 0.7,
        pause_ms: int = 350,
        normalize: bool = True,
        clean_markdown: bool = True,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        turns = parse_dialogue(script)
        if not turns:
            raise ValueError("Kịch bản hội thoại trống. Hãy dùng định dạng: [Mai Anh]: Xin chào!")

        sr = self.sample_rate
        total = len(turns)
        silence = np.zeros(int(sr * max(0, int(pause_ms)) / 1000.0), dtype=np.float32)
        pieces: list[np.ndarray] = []
        speakers_used: set[str] = set()

        for idx, turn in enumerate(turns, start=1):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy tác vụ hội thoại.")
            vid = self._resolve_voice_id(turn.speaker or default_voice)
            speakers_used.add(vid)
            if progress_cb:
                progress_cb(idx - 1, total, f"Đang đọc lượt {idx}/{total} ({vid}): {turn.text[:55]}")

            audio, _ = self.synthesize(
                turn.text,
                voice=vid,
                temperature=temperature,
                speed=speed,
                clean_markdown=clean_markdown,
                normalize=normalize,
                use_cache=True,
            )
            if len(audio) > 0:
                pieces.append(apply_edge_fade(audio, sr, fade_ms=5.0))
                if idx < total and len(silence) > 0:
                    pieces.append(silence)

            if progress_cb:
                progress_cb(idx, total, f"Xong lượt {idx}/{total} ({vid})")

        if not pieces:
            raise ValueError("Không tạo được âm thanh nào từ kịch bản hội thoại.")

        merged = self._concat_and_free(pieces)
        return merged, {
            "turns": total,
            "speakers": sorted(speakers_used),
            "dur_sec": len(merged) / float(sr),
        }

    def synthesize_long_text(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        temperature: float = 0.7,
        pause_ms: int = 300,
        normalize: bool = True,
        clean_markdown: bool = True,
        math_mode: bool = False,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        cleaned_full = self._prepare_text(text, clean_markdown)
        segments = split_long_text_segments(cleaned_full, max_chars=260)
        if not segments:
            raise ValueError("Văn bản trống.")

        sr = self.sample_rate
        total = len(segments)
        silence = np.zeros(int(sr * max(0, int(pause_ms)) / 1000.0), dtype=np.float32)
        pieces: list[np.ndarray] = []

        for idx, seg in enumerate(segments, start=1):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy tác vụ đọc văn bản dài.")
            if progress_cb:
                progress_cb(idx - 1, total, f"Đang đọc đoạn {idx}/{total}: {seg[:55]}")

            audio, _ = self.synthesize(
                seg,
                voice=voice,
                temperature=temperature,
                speed=speed,
                clean_markdown=False,  # already cleaned
                math_mode=math_mode,
                normalize=normalize,
                use_cache=True,
            )
            if len(audio) > 0:
                pieces.append(apply_edge_fade(audio, sr, fade_ms=5.0))
                if idx < total and len(silence) > 0:
                    pieces.append(silence)

            if progress_cb:
                progress_cb(idx, total, f"Xong đoạn {idx}/{total}")

        if not pieces:
            raise ValueError("Không tạo được âm thanh nào.")

        merged = self._concat_and_free(pieces)
        return merged, {
            "segments": total,
            "dur_sec": len(merged) / float(sr),
        }
