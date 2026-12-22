from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

BASE_DIR = Path(__file__).parent.resolve()
SETTINGS_PATH = BASE_DIR / "settings.json"


def _load_cfg() -> dict:
    cfg = {"host": "0.0.0.0", "port": 8001, "open_browser": True}
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update(data)
        except Exception:
            pass
    if os.environ.get("VIENEU_HOST"):
        cfg["host"] = os.environ["VIENEU_HOST"]
    if os.environ.get("VIENEU_PORT"):
        cfg["port"] = int(os.environ["VIENEU_PORT"])
    if os.environ.get("VIENEU_NO_BROWSER") == "1":
        cfg["open_browser"] = False
    return cfg


def _open_browser_when_ready(port: int) -> None:
    url = f"http://127.0.0.1:{port}"
    health_url = f"{url}/health"
    for _ in range(120):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            continue


def main() -> None:
    os.chdir(BASE_DIR)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    local_cache = BASE_DIR / "models" / "hf_cache"
    if local_cache.exists() and not os.environ.get("HF_HUB_CACHE"):
        os.environ["HF_HUB_CACHE"] = str(local_cache)

    cfg = _load_cfg()
    host = str(cfg.get("host") or "0.0.0.0").strip() or "0.0.0.0"
    port = int(cfg.get("port") or 8001)
    open_browser = bool(cfg.get("open_browser", True))

    print("=" * 58, flush=True)
    print("  VieNeu-TTS v3 Turbo Pro (ONNX CPU - Portable)", flush=True)
    print(f"  Web UI : http://127.0.0.1:{port}", flush=True)
    print(f"  API Doc: http://127.0.0.1:{port}/docs", flush=True)
    print("  Chinh cau hinh rieng cho may nay trong settings.json", flush=True)
    print("=" * 58, flush=True)

    if open_browser:
        threading.Thread(target=_open_browser_when_ready, args=(port,), daemon=True).start()

    uvicorn.run("server:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
