from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
SETTINGS_PATH = BASE_DIR / "settings.json"
SPLASH_PATH = BASE_DIR / "static" / "splash.html"


def _resolve_app_profile_dir() -> Path:
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
        return Path(local_app) / "VieNeu-TTS-Pro" / "app_profile_v2"
    return BASE_DIR / "cache" / "app_profile_v2"


APP_PROFILE_DIR = _resolve_app_profile_dir()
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


def _is_server_alive(port: int, timeout: float = 0.8) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _find_chromium_browser() -> str | None:
    """Locate Edge / Chrome / Brave so we can open a clean standalone App Window (no address bar)."""
    if sys.platform == "win32":
        program_files = [
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rel_candidates = [
            r"Microsoft\Edge\Application\msedge.exe",
            r"Google\Chrome\Application\chrome.exe",
            r"BraveSoftware\Brave-Browser\Application\brave.exe",
        ]
        for root in program_files:
            if not root:
                continue
            for rel in rel_candidates:
                cand = Path(root) / rel
                if cand.is_file():
                    return str(cand)
        for name in ("msedge", "chrome", "brave"):
            found = shutil.which(name)
            if found:
                return found
        return None

    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _open_app_window(url: str) -> None:
    """Open a dedicated Chromium --app window (native desktop look, zero tabs/address bar)."""
    browser = _find_chromium_browser()
    if browser:
        try:
            os.environ["VIENEU_APP_BROWSER"] = Path(browser).name
            legacy_profile = APP_PROFILE_DIR.parent / "app_profile"
            if legacy_profile.is_dir() and legacy_profile != APP_PROFILE_DIR:
                shutil.rmtree(legacy_profile, ignore_errors=True)
            APP_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            cmd = [
                browser,
                f"--app={url}",
                "--window-size=1140,820",
                f"--user-data-dir={APP_PROFILE_DIR}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-sync",
                "--disable-background-mode",
                "--blink-settings=forceDarkModeEnabled=false",
                "--disable-features=msEdgeSidebarV2,WebContentsForceDark,AutoDarkMode,msImplicitSignin",
            ]
            kwargs: dict = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "stdin": subprocess.DEVNULL,
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0)
            subprocess.Popen(cmd, **kwargs)
            return
        except Exception:
            pass
    webbrowser.open(url)


def _open_when_ready(port: int, use_app_window: bool) -> None:
    url = f"http://127.0.0.1:{port}"
    for _ in range(360):
        time.sleep(0.15)
        if _is_server_alive(port, timeout=1.0):
            if use_app_window:
                _open_app_window(url)
            else:
                webbrowser.open(url)
            return


def _run_server_worker() -> None:
    import uvicorn
    from log_buffer import install_log_capture

    os.chdir(BASE_DIR)
    # If we just auto-updated from an older flat Portable install, reorganize cleanly into app/ now!
    if os.environ.get("VIENEU_IS_RESTART") == "1":
        try:
            from updater import spawn_flat_to_app_migrator

            if spawn_flat_to_app_migrator():
                os._exit(0)
        except Exception:
            pass
    install_log_capture()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    local_cache = BASE_DIR / "models" / "hf_cache"
    if local_cache.exists() and not os.environ.get("HF_HUB_CACHE"):
        os.environ["HF_HUB_CACHE"] = str(local_cache)

    cfg = _load_cfg()
    host = str(cfg.get("host") or "0.0.0.0").strip() or "0.0.0.0"
    port = int(cfg.get("port") or 8001)
    open_browser = bool(cfg.get("open_browser", True))
    app_mode = os.environ.get("VIENEU_APP_MODE") == "1"
    if os.environ.get("VIENEU_IS_RESTART") == "1" or os.environ.get("VIENEU_SPLASH_OPENED") == "1":
        open_browser = False

    print("=" * 58, flush=True)
    print("  VieNeu-TTS v3 Turbo Pro (ONNX CPU - Portable)", flush=True)
    print(f"  Web UI : http://127.0.0.1:{port}", flush=True)
    print(f"  API Doc: http://127.0.0.1:{port}/docs", flush=True)
    print("  Chinh cau hinh rieng cho may nay trong settings.json", flush=True)
    print("=" * 58, flush=True)

    if open_browser:
        threading.Thread(target=_open_when_ready, args=(port, app_mode), daemon=True).start()

    uvicorn.run("server:app", host=host, port=port, log_level="info", use_colors=False)


def _apply_pending_bat_updates() -> None:
    """Safely swap staged .bat.pending files when not executing inside cmd.exe."""
    if os.environ.get("VIENEU_LAUNCHED_BY_BAT") == "1":
        return
    for name in ("start.bat", "start-console.bat"):
        pending = BASE_DIR / f"{name}.pending"
        target = BASE_DIR / name
        if pending.exists():
            try:
                os.replace(pending, target)
            except OSError:
                pass


def _run_supervisor(*, app_mode: bool) -> None:
    """Supervise the server worker so in-app updates & restarts run silently without CMD flashes."""
    _apply_pending_bat_updates()
    cfg = _load_cfg()
    port = int(cfg.get("port") or 8001)
    open_browser = bool(cfg.get("open_browser", True))

    # Single-instance guard: if server is already running on this port, just open the App Window!
    if _is_server_alive(port):
        if open_browser:
            url = f"http://127.0.0.1:{port}"
            if app_mode:
                _open_app_window(url)
            else:
                webbrowser.open(url)
        return

    splash_opened = False
    is_initial_restart = os.environ.get("VIENEU_IS_RESTART") == "1"
    if app_mode and open_browser and SPLASH_PATH.exists() and not is_initial_restart:
        splash_url = SPLASH_PATH.as_uri() + f"?port={port}"
        _open_app_window(splash_url)
        splash_opened = True

    is_restart = is_initial_restart
    while True:
        env = dict(os.environ)
        env["VIENEU_SUPERVISED"] = "1"
        env["VIENEU_APP_MODE"] = "1" if app_mode else "0"
        if is_restart:
            env["VIENEU_IS_RESTART"] = "1"
        else:
            env.pop("VIENEU_IS_RESTART", None)
        if splash_opened:
            env["VIENEU_SPLASH_OPENED"] = "1"
        else:
            env.pop("VIENEU_SPLASH_OPENED", None)

        popen_kwargs: dict = {"env": env}
        if app_mode and sys.platform == "win32":
            # Prevent any black CMD console from flashing on startup or auto-update restart
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            popen_kwargs["stdin"] = subprocess.DEVNULL
            popen_kwargs["stdout"] = subprocess.DEVNULL
            popen_kwargs["stderr"] = subprocess.DEVNULL

        proc = subprocess.run([sys.executable, str(BASE_DIR / "launcher.py"), "--worker"], **popen_kwargs)
        if proc.returncode == RESTART_EXIT_CODE:
            if not app_mode:
                print("\n[VieNeu-TTS] Da cai ban cap nhat moi — dang tu dong khoi dong lai...\n", flush=True)
            is_restart = True
            splash_opened = False
            time.sleep(1.0)
            continue
        sys.exit(proc.returncode)


def main() -> None:
    app_mode = ("--app" in sys.argv) or (os.environ.get("VIENEU_APP_MODE") == "1")
    if "--console" in sys.argv:
        app_mode = False

    if "--worker" in sys.argv:
        _run_server_worker()
    elif os.environ.get("VIENEU_LAUNCHED_BY_BAT") == "1" and not app_mode:
        os.environ["VIENEU_SUPERVISED"] = "1"
        _run_server_worker()
    else:
        _run_supervisor(app_mode=app_mode)


if __name__ == "__main__":
    main()
