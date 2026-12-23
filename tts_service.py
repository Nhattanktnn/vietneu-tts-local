from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Generator

import numpy as np
import soundfile as sf
import soxr
from vieneu import Vieneu
from vieneu_utils.core_utils import strip_encoder_pad_frame

from audio_utils import apply_edge_fade, apply_speed, apply_speed_and_pitch, normalize_loudness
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
    def __init__(self) -> None:
        self.settings = load_settings()
        self.dictionary = load_dictionary()
        self.cache = DiskAudioCache(CACHE_DIR, max_mb=int(self.settings.get("cache_max_mb", 200)))
        PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
        CUSTOM_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        VOICE_PACKS_DIR.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self.engine: Any = None
        self.precision: str = str(self.settings.get("precision", "int8")).lower()
        self.threads: int = _resolve_threads(self.settings.get("threads", "auto"))
        self.sample_rate: int = 48000

        self.preset_voices: list[dict[str, str]] = []
        self.preset_id_set: set[str] = set()
        self.preset_obj_cache: dict[str, Any] = {}
        self.pack_voices: dict[str, dict[str, Any]] = {}
        self.custom_voices: dict[str, dict[str, Any]] = {}
        self.default_voice: str = str(self.settings.get("default_voice", "Mai Anh"))

        self._load_voice_packs_from_disk()
        self._load_custom_voices_from_disk()
        self._init_engine(self.precision)
        if self.settings.get("warmup_on_start", True):
            self._warmup()

    def _has_local_onnx(self, precision: str) -> bool:
        sub = "onnx_int8" if precision == "int8" else "onnx_update"
        hf_root = Path(os.environ.get("HF_HUB_CACHE") or (BASE_DIR / "models" / "hf_cache"))
        v3_snaps = hf_root / "models--pnnbao-ump--VieNeu-TTS-v3-Turbo" / "snapshots"
        codec_snaps = hf_root / "models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX" / "snapshots"
        has_v3 = v3_snaps.exists() and any((s / sub / "vieneu_backbone_shared.data").exists() for s in v3_snaps.iterdir() if s.is_dir())
        has_codec = codec_snaps.exists() and any((s / "moss_audio_tokenizer_decode_full.onnx").exists() for s in codec_snaps.iterdir() if s.is_dir())
        return has_v3 and has_codec

    def _init_engine(self, precision: str) -> None:
        local_hf_cache = BASE_DIR / "models" / "hf_cache"
        if local_hf_cache.exists() and not os.environ.get("HF_HUB_CACHE"):
            os.environ["HF_HUB_CACHE"] = str(local_hf_cache)
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        prec = "int8" if str(precision).lower() == "int8" else "fp32"
        # Skip 15+ HF Hub ETag network checks on startup when model files are already cached locally
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        if self._has_local_onnx(prec):
            os.environ["HF_HUB_OFFLINE"] = "1"
        elif prev_offline == "1":
            os.environ.pop("HF_HUB_OFFLINE", None)

        threads = _resolve_threads(self.settings.get("threads", "auto"))
        try:
            eng = Vieneu(precision=prec, threads=threads)
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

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

        self.engine = eng
        self.precision = prec
        self.threads = threads
        self.sample_rate = int(getattr(eng, "sample_rate", 48000))
        self.preset_voices = parsed
        self.preset_id_set = {v["id"] for v in parsed}
        self.preset_obj_cache = {}

        if self.default_voice not in self.preset_id_set and self.default_voice not in self.custom_voices:
            if "Mai Anh" in self.preset_id_set:
                self.default_voice = "Mai Anh"
            elif parsed:
                self.default_voice = parsed[0]["id"]

    def _warmup(self) -> None:
        try:
            v_obj = self._resolve_voice_obj(self.default_voice)
            with self._lock:
                _ = self.engine.infer(
                    "Xin chào.",
                    voice=v_obj,
                    temperature=0.7,
                    apply_watermark=False,
                )
        except Exception:
            pass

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
                        strip_encoder_pad_frame(np.asarray(codes_raw, dtype=np.int64))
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
                z = np.load(npz_path)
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
            self.preset_obj_cache[voice_id] = (
                self.engine.get_preset_voice(voice_id)
                if hasattr(self.engine, "get_preset_voice")
                else voice_id
            )
        return self.preset_obj_cache[voice_id]

    def enroll_custom_voice(self, name: str, ref_audio_path: str | Path) -> dict[str, str]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tên giọng clone không được để trống.")
        vid = _slugify(clean_name)
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        if self._has_local_onnx(self.precision):
            os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            with self._lock:
                speaker_emb, ref_codes = self.engine._enroll_reference(
                    str(ref_audio_path), denoise=True, use_ref_codes=True
                )
                # Release one-shot enrollment ONNX sessions (~600-700 MB RAM) once vectors are saved
                inner = getattr(self.engine, "engine", None)
                if inner is not None:
                    if hasattr(inner, "speaker_encoder"):
                        inner.speaker_encoder = None
                    if hasattr(inner, "_sess_codec_enc"):
                        inner._sess_codec_enc = None
            import gc
            gc.collect()
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
        if speaker_emb is None:
            raise RuntimeError("Không thể trích xuất vector giọng nói từ file mẫu.")

        npz_path = CUSTOM_VOICES_DIR / f"{vid}.npz"
        meta_path = CUSTOM_VOICES_DIR / f"{vid}.json"
        np.savez_compressed(
            npz_path,
            speaker_emb=np.asarray(speaker_emb, dtype=np.float32),
            codes=np.asarray(ref_codes, dtype=np.int64) if ref_codes is not None else np.array([], dtype=np.int64),
        )
        meta = {"id": vid, "name": clean_name, "created_at": int(time.time())}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        self.custom_voices[vid] = {
            "id": vid,
            "name": clean_name,
            "label": f"[Clone] {clean_name}",
            "description": "Giọng clone tùy chỉnh",
            "speaker_emb": np.asarray(speaker_emb, dtype=np.float32),
            "codes": np.asarray(ref_codes, dtype=np.int64) if ref_codes is not None else None,
        }
        return {"id": vid, "name": clean_name, "label": self.custom_voices[vid]["label"]}

    def blend_voices(self, name: str, voice_a: str, voice_b: str, weight_a: float = 0.5) -> dict[str, str]:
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
        self.custom_voices[vid] = {
            "id": vid,
            "name": clean_name,
            "label": label,
            "description": desc,
            "speaker_emb": blended_emb,
            "codes": None,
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
        prec = "int8" if precision.lower() == "int8" else "fp32"
        if prec == self.precision:
            return {"precision": self.precision, "reloaded": False, "reload_sec": 0.0}
        t0 = time.perf_counter()
        with self._lock:
            self._init_engine(prec)
        self.settings["precision"] = prec
        save_settings(self.settings)
        return {"precision": self.precision, "reloaded": True, "reload_sec": round(time.perf_counter() - t0, 2)}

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
                    arr = soxr.resample(arr, self.sample_rate, out_sr, quality="HQ").astype(np.float32)
                pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype("<i2")
                step = out_sr // 4
                for i in range(0, len(pcm16), step):
                    if cancel_event and cancel_event.is_set():
                        return
                    yield pcm16[i : i + step].tobytes()
            return _cached_gen(), meta

        v_obj = self._resolve_voice_obj(voice_id)
        use_rc = ref_flag and (v_obj.get("codes") is not None if isinstance(v_obj, dict) else True)
        watermark = bool(self.settings.get("apply_watermark", False))

        def _live_gen() -> Generator[bytes, None, None]:
            collected_48k: list[np.ndarray] = []
            aborted = False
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
                        soxr.resample(arr_proc, self.sample_rate, out_sr, quality="HQ").astype(np.float32)
                        if out_sr != self.sample_rate
                        else arr_proc
                    )
                    pcm16 = np.clip(arr_out * 32767.0, -32768, 32767).astype("<i2")
                    yield pcm16.tobytes()

            if not aborted and ckey is not None and collected_48k:
                self.cache.put(ckey, np.concatenate(collected_48k))

        return _live_gen(), meta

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
        for start_s, clip in placed:
            pos = max(start_s, cursor)
            end_pos = pos + len(clip)
            if end_pos > len(timeline):
                extra = np.zeros(end_pos - len(timeline) + int(sr * 0.2), dtype=np.float32)
                timeline = np.concatenate([timeline, extra])
            timeline[pos:end_pos] += clip
            cursor = end_pos + int(sr * 0.02)

        timeline = np.clip(timeline, -1.0, 1.0)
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

        merged = np.concatenate(pieces).astype(np.float32, copy=False)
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

        merged = np.concatenate(pieces).astype(np.float32, copy=False)
        return merged, {
            "segments": total,
            "dur_sec": len(merged) / float(sr),
        }
