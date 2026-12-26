from __future__ import annotations

import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).parent.resolve()
VERSION_PATH = BASE_DIR / "version.json"
BACKUP_ROOT = BASE_DIR / "_backup_update"
DEFAULT_REPO = "Nhattanktnn/vietneu-tts-local"
RESTART_EXIT_CODE = 42

# Paths that belong to user data or heavy runtime and must NEVER be overwritten or deleted
PROTECTED_TOP_DIRS = frozenset(
    {
        "python",
        "models",
        "custom_voices",
        "cache",
        "logs",
        "_backup_update",
        ".git",
        ".venv",
        "venv",
        "outputs",
        "__pycache__",
    }
)
PROTECTED_FILES = frozenset({"dictionary.json", ".env"})

_state_lock = threading.Lock()
_update_state: dict[str, Any] = {
    "status": "idle",  # idle | running | restarting | done | error
    "percent": 0,
    "message": "",
    "error": None,
    "target_version": None,
    "installed_version": None,
    "pip_updated": False,
    "needs_manual_restart": False,
}


def parse_semver(ver: str) -> tuple[int, ...]:
    cleaned = str(ver or "").strip().lstrip("vV")
    nums = [int(x) for x in re.findall(r"\d+", cleaned)]
    return tuple(nums) if nums else (0,)


def is_newer_version(latest: str, current: str) -> bool:
    lv = parse_semver(latest)
    cv = parse_semver(current)
    max_len = max(len(lv), len(cv))
    lv_pad = lv + (0,) * (max_len - len(lv))
    cv_pad = cv + (0,) * (max_len - len(cv))
    return lv_pad > cv_pad


def get_local_version_info() -> dict[str, Any]:
    info = {"version": "6.3.0", "repo": DEFAULT_REPO, "channel": "release"}
    if VERSION_PATH.exists():
        try:
            data = json.loads(VERSION_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                info.update({k: v for k, v in data.items() if v is not None})
        except Exception:
            pass
    info["version"] = str(info.get("version") or "6.3.0").strip().lstrip("vV")
    info["repo"] = str(info.get("repo") or DEFAULT_REPO).strip()
    return info


def get_update_state() -> dict[str, Any]:
    with _state_lock:
        return dict(_update_state)


def _set_state(**kwargs: Any) -> None:
    with _state_lock:
        _update_state.update(kwargs)


def _load_github_token() -> str:
    env_tok = (os.environ.get("VIENEU_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    settings_path = BASE_DIR / "settings.json"
    if settings_path.exists():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return str(data.get("github_token") or "").strip()
        except Exception:
            pass
    return ""


def has_github_token() -> bool:
    return bool(_load_github_token())


def save_github_token(token: str) -> bool:
    settings_path = BASE_DIR / "settings.json"
    cfg: dict[str, Any] = {}
    if settings_path.exists():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg = data
        except Exception:
            cfg = {}
    cfg["github_token"] = token.strip()
    settings_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return bool(cfg["github_token"])


def _ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


def _github_headers(token: str = "") -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "VieNeu-TTS-Local-Pro-Updater/6.3",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _github_get_json(url: str, token: str = "", timeout: int = 15) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=_github_headers(token))
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(
                "Kho GitHub đang để Riêng tư (Private) nên không thể kiểm tra tự động khi chưa có Token. "
                "Hãy dán GitHub Token (quyền Contents: Read) vào ô bên dưới hoặc chuyển repo sang Public."
            ) from exc
        if exc.code == 401:
            raise RuntimeError("GitHub Token không hợp lệ hoặc đã hết hạn (HTTP 401).") from exc
        if exc.code == 403:
            raise RuntimeError("GitHub API đang giới hạn tần suất (Rate Limit) hoặc Token thiếu quyền.") from exc
        raise RuntimeError(f"Lỗi kiểm tra GitHub Release (HTTP {exc.code}).") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Không kết nối được tới GitHub: {exc.reason}") from exc


def _github_latest_via_redirect(repo: str, timeout: int = 15) -> dict[str, Any]:
    """Rate-limit-free fallback for public repos: follow /releases/latest redirect."""
    url = f"https://github.com/{repo}/releases/latest"
    req = urllib.request.Request(url, headers={"User-Agent": "VieNeu-TTS-Local-Pro-Updater/6.3"})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
        final_url = resp.geturl()
    m = re.search(r"/releases/tag/([^/?#]+)", final_url)
    if not m:
        raise RuntimeError("Chưa tìm thấy bản phát hành (Release) nào trên GitHub.")
    tag = urllib.parse.unquote(m.group(1)).strip()
    return {
        "tag_name": tag,
        "name": f"VieNeu-TTS Local Pro {tag}",
        "body": "",
        "published_at": "",
        "html_url": final_url,
        "zipball_url": f"https://github.com/{repo}/archive/refs/tags/{tag}.zip",
    }


def _github_latest_via_gh_cli(repo: str) -> dict[str, Any] | None:
    gh_bin = shutil.which("gh")
    if not gh_bin:
        return None
    try:
        res = subprocess.run(
            [gh_bin, "api", f"repos/{repo}/releases/latest"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout)
    except Exception:
        pass
    return None


def check_for_update() -> dict[str, Any]:
    local = get_local_version_info()
    repo = local["repo"]
    current_ver = local["version"]
    token = _load_github_token()

    release: dict[str, Any] | None = None
    first_err: Exception | None = None
    try:
        release = _github_get_json(f"https://api.github.com/repos/{repo}/releases/latest", token=token)
    except Exception as exc:
        first_err = exc
        if not token:
            try:
                release = _github_latest_via_redirect(repo)
            except Exception:
                release = _github_latest_via_gh_cli(repo)
        else:
            release = _github_latest_via_gh_cli(repo)

    if release is None:
        raise first_err or RuntimeError("Không thể kiểm tra bản phát hành mới trên GitHub.")

    tag = str(release.get("tag_name") or "").strip()
    latest_ver = tag.lstrip("vV") or current_ver
    has_update = is_newer_version(latest_ver, current_ver)
    zip_url = str(release.get("zipball_url") or "")
    if tag and not token and (not zip_url or "api.github.com" in zip_url):
        # For public repos without a token, prefer codeload archive URL (no REST API rate limit)
        zip_url = f"https://github.com/{repo}/archive/refs/tags/{tag}.zip"

    return {
        "repo": repo,
        "current_version": current_ver,
        "latest_version": latest_ver,
        "tag_name": tag or f"v{latest_ver}",
        "has_update": has_update,
        "has_github_token": bool(token),
        "release_name": str(release.get("name") or tag or f"v{latest_ver}"),
        "release_notes": str(release.get("body") or "").strip(),
        "published_at": str(release.get("published_at") or ""),
        "release_url": str(release.get("html_url") or f"https://github.com/{repo}/releases"),
        "zipball_url": zip_url,
    }


def _should_skip_relpath(rel: Path) -> bool:
    parts = rel.parts
    if not parts:
        return True
    top = parts[0]
    if top in PROTECTED_TOP_DIRS:
        return True
    if len(parts) == 1 and top in PROTECTED_FILES:
        return True
    if top.startswith(".") and top not in (".gitignore",):
        return True
    return False


def _merge_settings_file(old_path: Path, new_path: Path) -> None:
    try:
        new_cfg = json.loads(new_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(new_cfg, dict):
        return
    if not old_path.exists():
        old_path.write_text(json.dumps(new_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return
    try:
        old_cfg = json.loads(old_path.read_text(encoding="utf-8"))
        if not isinstance(old_cfg, dict):
            old_cfg = {}
    except Exception:
        old_cfg = {}
    # Keep all existing user settings; only append newly introduced default keys
    merged = dict(new_cfg)
    merged.update(old_cfg)
    tmp = old_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, old_path)


def _prune_old_backups(keep: int = 2) -> None:
    if not BACKUP_ROOT.exists():
        return
    dirs = sorted([d for d in BACKUP_ROOT.iterdir() if d.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    for old_dir in dirs[keep:]:
        shutil.rmtree(old_dir, ignore_errors=True)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    name_l = dst.name.lower()
    is_win_script = name_l.endswith((".bat", ".vbs"))

    # Never overwrite a .bat file in-place while cmd.exe is actively executing it
    # (cmd.exe tracks a raw byte offset and corrupts commands if file length changes mid-run).
    if name_l in ("start.bat", "start-console.bat") and os.environ.get("VIENEU_LAUNCHED_BY_BAT") == "1":
        target = dst.parent / f"{dst.name}.pending"
    else:
        target = dst

    tmp = target.parent / f".{target.name}.upd_tmp"
    if is_win_script:
        raw_txt = src.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\n", "\r\n")
        tmp.write_bytes(raw_txt.encode("utf-8"))
    else:
        shutil.copy2(src, tmp)

    try:
        os.replace(tmp, target)
    except PermissionError:
        if name_l in ("start.bat", "start-console.bat"):
            pending = dst.parent / f"{dst.name}.pending"
            os.replace(tmp, pending)
            return
        tmp.unlink(missing_ok=True)
        raise


def _maybe_install_requirements(old_req_text: str, new_req_path: Path) -> bool:
    if not new_req_path.exists():
        return False
    new_req_text = new_req_path.read_text(encoding="utf-8", errors="ignore").strip()
    if new_req_text == old_req_text.strip():
        return False
    try:
        chk = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if chk.returncode != 0:
            return False
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-input", "-r", str(new_req_path)],
            capture_output=True,
            text=True,
            timeout=240,
        )
        return res.returncode == 0
    except Exception:
        return False


def _should_migrate_flat_portable() -> bool:
    """True when running a flat Windows Portable install that can be organized into app/."""
    return (
        sys.platform == "win32"
        and os.environ.get("VIENEU_SKIP_MIGRATE") != "1"
        and BASE_DIR.name.lower() != "app"
        and (BASE_DIR / "python" / "python.exe").exists()
        and (BASE_DIR / "VieNeu-TTS Pro.vbs").exists()
        and not (BASE_DIR / ".git").exists()
        and not (BASE_DIR / "app" / "python" / "python.exe").exists()
    )


def build_flat_to_app_migrator_ps1(root_dir: Path) -> str:
    """Generate a self-deleting PowerShell script that moves a flat Portable folder into app/."""
    root_escaped = str(root_dir).replace("'", "''")
    return f"""$ErrorActionPreference = 'SilentlyContinue'
$root = '{root_escaped}'
$appDir = Join-Path $root 'app'
$keepNames = @('app', 'VieNeu-TTS Pro.vbs', 'Tao-Loi-Tat-Desktop.vbs')
$dropFiles = @('Dockerfile', 'docker-compose.yml', '.gitignore', '.gitattributes')

Start-Sleep -Seconds 2
if (-not (Test-Path -LiteralPath $appDir)) {{
    New-Item -ItemType Directory -Path $appDir -Force | Out-Null
}}

# Wait for python.exe to fully exit and release DLL locks before moving anything
$pySrc = Join-Path $root 'python'
$pyDst = Join-Path $appDir 'python'
$movedPy = $false
for ($i = 0; $i -lt 20; $i++) {{
    if (Test-Path -LiteralPath $pyDst) {{
        $movedPy = $true
        break
    }}
    try {{
        Move-Item -LiteralPath $pySrc -Destination $pyDst -ErrorAction Stop
        $movedPy = $true
        break
    }} catch {{
        Start-Sleep -Seconds 1
    }}
}}

if ($movedPy) {{
    $items = Get-ChildItem -LiteralPath $root -Force
    foreach ($item in $items) {{
        if ($keepNames -contains $item.Name) {{ continue }}
        if ($dropFiles -contains $item.Name) {{
            Remove-Item -LiteralPath $item.FullName -Recurse -Force -ErrorAction SilentlyContinue
            continue
        }}
        $target = Join-Path $appDir $item.Name
        Move-Item -LiteralPath $item.FullName -Destination $target -Force -ErrorAction SilentlyContinue
    }}
    foreach ($bat in @('start.bat', 'start-console.bat')) {{
        $pend = Join-Path $appDir ($bat + '.pending')
        $dest = Join-Path $appDir $bat
        if (Test-Path -LiteralPath $pend) {{
            Move-Item -LiteralPath $pend -Destination $dest -Force -ErrorAction SilentlyContinue
        }}
    }}
}} else {{
    $env:VIENEU_SKIP_MIGRATE = '1'
}}

$env:VIENEU_IS_RESTART = '1'
$vbs = Join-Path $root 'VieNeu-TTS Pro.vbs'
if (Test-Path -LiteralPath $vbs) {{
    Start-Process -FilePath 'wscript.exe' -ArgumentList ('"' + $vbs + '"') -WorkingDirectory $root -WindowStyle Hidden
}}
Remove-Item -LiteralPath $PSCommandPath -Force -ErrorAction SilentlyContinue
"""


def spawn_flat_to_app_migrator() -> bool:
    """Spawn detached PowerShell migrator to reorganize flat Portable folder into app/ after exit."""
    if not _should_migrate_flat_portable():
        return False
    ps_bin = shutil.which("powershell") or shutil.which("powershell.exe")
    if not ps_bin:
        return False
    try:
        script_path = Path(tempfile.gettempdir()) / f"vieneu_migrate_app_{os.getpid()}.ps1"
        script_text = build_flat_to_app_migrator_ps1(BASE_DIR)
        # UTF-8 with BOM so Windows PowerShell 5.1 reads Vietnamese/Unicode folder paths accurately
        script_path.write_bytes(b"\xef\xbb\xbf" + script_text.encode("utf-8"))
        subprocess.Popen(
            [
                ps_bin,
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0),
        )
        return True
    except Exception:
        return False


def _schedule_restart(delay_sec: float = 1.6) -> None:
    def _exit_soon() -> None:
        time.sleep(delay_sec)
        if spawn_flat_to_app_migrator():
            # Exit 0 so supervisor also exits cleanly and unlocks python/ for migration
            os._exit(0)
        os._exit(RESTART_EXIT_CODE)

    threading.Thread(target=_exit_soon, daemon=True).start()


def _run_update_worker(force: bool = False) -> None:
    tmp_dir: Path | None = None
    backup_dir: Path | None = None
    copied_targets: list[Path] = []
    try:
        _set_state(
            status="running",
            percent=8,
            message="Đang kiểm tra bản phát hành mới nhất trên GitHub...",
            error=None,
            pip_updated=False,
        )
        info = check_for_update()
        target_ver = info["latest_version"]
        if not info["has_update"] and not force:
            _set_state(
                status="done",
                percent=100,
                target_version=target_ver,
                installed_version=info["current_version"],
                message=f"Bạn đang dùng phiên bản mới nhất (v{info['current_version']}).",
            )
            return

        zip_url = info.get("zipball_url")
        if not zip_url:
            raise RuntimeError("Không tìm thấy đường dẫn tải gói mã nguồn của bản phát hành.")

        _set_state(
            percent=18,
            target_version=target_ver,
            message=f"Đang tải bản cập nhật v{target_ver} từ GitHub...",
        )

        tmp_dir = Path(tempfile.mkdtemp(prefix="vieneu_upd_"))
        zip_path = tmp_dir / "release.zip"
        token = _load_github_token()

        downloaded_ok = False
        try:
            req = urllib.request.Request(zip_url, headers=_github_headers(token))
            with urllib.request.urlopen(req, timeout=120, context=_ssl_context()) as resp, open(zip_path, "wb") as out_f:
                total_hdr = resp.headers.get("Content-Length")
                total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
                downloaded = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = 18 + int(round(min(downloaded / total_bytes, 1.0) * 32))
                        _set_state(
                            percent=pct,
                            message=f"Đang tải v{target_ver}... ({downloaded / (1024 * 1024):.1f} MB)",
                        )
            downloaded_ok = True
        except Exception as dl_err:
            gh_bin = shutil.which("gh")
            if gh_bin and info.get("tag_name"):
                _set_state(percent=32, message=f"Đang tải v{target_ver} qua GitHub CLI...")
                with open(zip_path, "wb") as out_f:
                    proc = subprocess.run(
                        [gh_bin, "api", f"repos/{info['repo']}/zipball/{info['tag_name']}"],
                        stdout=out_f,
                        stderr=subprocess.PIPE,
                        timeout=120,
                    )
                if proc.returncode == 0 and zip_path.stat().st_size > 1000:
                    downloaded_ok = True
            if not downloaded_ok:
                raise dl_err

        _set_state(percent=54, message="Đang giải nén và kiểm tra tính toàn vẹn...")
        extract_dir = tmp_dir / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        top_entries = [p for p in extract_dir.iterdir() if p.is_dir()]
        src_root = top_entries[0] if len(top_entries) == 1 else extract_dir
        if not (src_root / "server.py").exists() or not (src_root / "static" / "index.html").exists():
            raise RuntimeError("Gói cập nhật không hợp lệ (thiếu server.py hoặc static/index.html).")

        _set_state(percent=64, message="Đang sao lưu phiên bản hiện tại (giữ nguyên giọng clone & model)...")
        BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
        backup_dir = BACKUP_ROOT / time.strftime("%Y%m%d_%H%M%S")
        backup_dir.mkdir(parents=True, exist_ok=True)

        old_req_text = ""
        old_req_path = BASE_DIR / "requirements.txt"
        if old_req_path.exists():
            old_req_text = old_req_path.read_text(encoding="utf-8", errors="ignore")

        is_nested_portable = (
            BASE_DIR.name.lower() == "app"
            and (BASE_DIR.parent / "VieNeu-TTS Pro.vbs").exists()
        )
        outer_launchers = {"VieNeu-TTS Pro.vbs", "Tao-Loi-Tat-Desktop.vbs"}
        portable_skip_files = {"Dockerfile", "docker-compose.yml", ".gitignore", ".gitattributes"}

        files_to_apply: list[tuple[Path, Path, Path]] = []
        for src_file in src_root.rglob("*"):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(src_root)
            if _should_skip_relpath(rel):
                continue
            if is_nested_portable and len(rel.parts) == 1 and rel.name in portable_skip_files:
                continue
            if is_nested_portable and len(rel.parts) == 1 and rel.name in outer_launchers:
                dst_file = BASE_DIR.parent / rel.name
            else:
                dst_file = BASE_DIR / rel
            files_to_apply.append((src_file, rel, dst_file))

        _set_state(percent=72, message=f"Đang áp dụng {len(files_to_apply)} tệp mới...")
        for src_file, rel, dst_file in files_to_apply:
            if dst_file.exists():
                bkp_target = backup_dir / rel
                bkp_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst_file, bkp_target)

            if rel.as_posix() == "settings.json":
                _merge_settings_file(dst_file, src_file)
            else:
                _atomic_copy(src_file, dst_file)
                copied_targets.append(dst_file)

        # Ensure version.json reflects the exact installed release tag
        ver_payload = {
            "version": target_ver,
            "repo": info["repo"],
            "channel": "release",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        VERSION_PATH.write_text(json.dumps(ver_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _prune_old_backups(keep=2)

        _set_state(percent=86, message="Đang kiểm tra thư viện Python (requirements.txt)...")
        pip_updated = _maybe_install_requirements(old_req_text, BASE_DIR / "requirements.txt")

        supervised = os.environ.get("VIENEU_SUPERVISED") == "1"
        _set_state(
            status="restarting",
            percent=100,
            installed_version=target_ver,
            pip_updated=pip_updated,
            needs_manual_restart=not supervised,
            message=(
                f"Đã cập nhật lên v{target_ver}! Đang tự động khởi động lại phần mềm..."
                if supervised
                else f"Đã cập nhật lên v{target_ver}! Đang đóng bản cũ — bạn chỉ cần mở lại start.bat."
            ),
        )
        _schedule_restart(delay_sec=1.6)
    except Exception as exc:
        # Automatic rollback if backup was created
        if backup_dir and backup_dir.exists() and copied_targets:
            try:
                for bkp_file in backup_dir.rglob("*"):
                    if bkp_file.is_file():
                        rel = bkp_file.relative_to(backup_dir)
                        shutil.copy2(bkp_file, BASE_DIR / rel)
            except Exception:
                pass
        _set_state(
            status="error",
            error=str(exc),
            message=f"Cập nhật thất bại (đã giữ nguyên bản cũ): {exc}",
        )
    finally:
        if tmp_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def start_update(*, force: bool = False) -> dict[str, Any]:
    with _state_lock:
        if _update_state["status"] in ("running", "restarting"):
            return dict(_update_state)
        _update_state.update(
            {
                "status": "running",
                "percent": 2,
                "message": "Đang khởi tạo trình cập nhật...",
                "error": None,
            }
        )
    threading.Thread(target=_run_update_worker, kwargs={"force": force}, daemon=True).start()
    return get_update_state()
