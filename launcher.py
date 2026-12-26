from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
SETTINGS_PATH = BASE_DIR / "settings.json"
RESTART_EXIT_CODE = 42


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


def _run_server_worker() -> None:
    import uvicorn

    os.chdir(BASE_DIR)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    local_cache = BASE_DIR / "models" / "hf_cache"
    if local_cache.exists() and not os.environ.get("HF_HUB_CACHE"):
        os.environ["HF_HUB_CACHE"] = str(local_cache)

    cfg = _load_cfg()
    host = str(cfg.get("host") or "0.0.0.0").strip() or "0.0.0.0"
    port = int(cfg.get("port") or 8001)
    open_browser = bool(cfg.get("open_browser", True))
    if os.environ.get("VIENEU_IS_RESTART") == "1":
        open_browser = False

    print("=" * 58, flush=True)
    print("  VieNeu-TTS v3 Turbo Pro (ONNX CPU - Portable)", flush=True)
    print(f"  Web UI : http://127.0.0.1:{port}", flush=True)
    print(f"  API Doc: http://127.0.0.1:{port}/docs", flush=True)
    print("  Chinh cau hinh rieng cho may nay trong settings.json", flush=True)
    print("=" * 58, flush=True)

    if open_browser:
        threading.Thread(target=_open_browser_when_ready, args=(port,), daemon=True).start()

    uvicorn.run("server:app", host=host, port=port, log_level="info")


def _run_supervisor() -> None:
    """Supervise the server worker so in-app updates restart seamlessly with zero manual steps."""
    is_restart = False
    while True:
        env = dict(os.environ)
        env["VIENEU_SUPERVISED"] = "1"
        if is_restart:
            env["VIENEU_IS_RESTART"] = "1"
        else:
            env.pop("VIENEU_IS_RESTART", None)

        proc = subprocess.run([sys.executable, str(BASE_DIR / "launcher.py"), "--worker"], env=env)
        if proc.returncode == RESTART_EXIT_CODE:
            print("\n[VieNeu-TTS] Da cai ban cap nhat moi — dang tu dong khoi dong lai...\n", flush=True)
            is_restart = True
            time.sleep(1.0)
            continue
        sys.exit(proc.returncode)


def main() -> None:
    if "--worker" in sys.argv or os.environ.get("VIENEU_LAUNCHED_BY_BAT") == "1":
        if os.environ.get("VIENEU_LAUNCHED_BY_BAT") == "1":
            os.environ["VIENEU_SUPERVISED"] = "1"
        _run_server_worker()
    else:
        _run_supervisor()


if __name__ == "__main__":
    main()
