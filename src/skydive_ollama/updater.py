"""Cross-platform auto-update checker and installer for Dilly AI 2.0 — STRATOS."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from . import __version__
from .config import UpdateConfig

logger = logging.getLogger(__name__)

_VERSION_RE = re.compile(
    r"^\s*v?(?P<major>\d+)(?:\.(?P<minor>\d+))?(?:\.(?P<patch>\d+))?"
    r"(?:(?P<pre_sep>[-.]?)(?P<pre_type>a|alpha|b|beta|rc|dev)(?P<pre_num>\d*))?"
    r"(?:\.post(?P<post>\d+))?",
    re.IGNORECASE,
)

_PRE_ORDER: dict[str, int] = {
    "dev": -4,
    "a": -3,
    "alpha": -3,
    "b": -2,
    "beta": -2,
    "rc": -1,
}

InstallKind = Literal["wheel", "archive", "git", "unknown"]


def parse_version(raw: str) -> tuple[int, int, int, int, int, int]:
    """Parse a semantic/PEP-440 version string into a comparable tuple.

    Returns (major, minor, patch, stage_rank, pre_num, post_num) where final
    releases have stage_rank=0 and pre-releases have negative stage_rank.
    """
    m = _VERSION_RE.match(raw.strip())
    if not m:
        return (0, 0, 0, -99, 0, 0)
    major = int(m.group("major"))
    minor = int(m.group("minor") or 0)
    patch = int(m.group("patch") or 0)
    pre_type = (m.group("pre_type") or "").lower()
    stage_rank = _PRE_ORDER.get(pre_type, 0) if pre_type else 0
    pre_num = int(m.group("pre_num") or 0) if pre_type else 0
    post_num = int(m.group("post") or 0)
    return (major, minor, patch, stage_rank, pre_num, post_num)


def normalize_version(raw: str) -> str:
    """Strip leading 'v' and whitespace from a release tag or version string."""
    cleaned = raw.strip()
    if cleaned.lower().startswith("v") and len(cleaned) > 1 and cleaned[1].isdigit():
        return cleaned[1:]
    return cleaned


def is_newer_version(candidate: str, current: str = __version__) -> bool:
    """Return True if candidate version is strictly newer than current."""
    return parse_version(candidate) > parse_version(current)


def is_safe_update_url(url: str) -> bool:
    """Ensure update download URLs use HTTPS (or localhost HTTP for tests)."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme == "https" and bool(parsed.netloc):
        return True
    if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost"):
        return True
    return False


def detect_git_checkout(package_file: Path | None = None) -> Path | None:
    """Return the Git repository root if running from an editable source checkout."""
    src_path = (package_file or Path(__file__)).resolve()
    for parent in (src_path.parent, *src_path.parents):
        if (parent / ".git").exists() and (parent / "pyproject.toml").is_file():
            return parent
    return None


@dataclass
class UpdateInfo:
    """Metadata describing the latest available STRATOS release."""

    current_version: str
    latest_version: str
    tag_name: str
    available: bool
    install_target: str = ""
    install_kind: InstallKind = "unknown"
    release_url: str = ""
    release_notes: str = ""
    published_at: str = ""
    asset_name: str = ""
    commit_sha: str = ""
    prerelease: bool = False
    skipped: bool = False
    error: str = ""

    @property
    def summary_line(self) -> str:
        if self.error:
            return f"Update check failed: {self.error}"
        if self.available:
            if self.commit_sha and self.tag_name == "main":
                return f"Update available: main@{self.commit_sha[:7]} (current v{self.current_version})"
            return f"Update available: v{self.latest_version} (current v{self.current_version})"
        return f"STRATOS is up to date (v{self.current_version})."


@dataclass
class UpdateResult:
    """Outcome of attempting to download and install a STRATOS update."""

    success: bool
    message: str
    new_version: str = ""
    restart_required: bool = False
    deferred_restart: bool = False


class UpdateError(RuntimeError):
    """Raised when checking for or installing a STRATOS update fails."""


def _select_wheel_asset(assets: list[dict[str, Any]]) -> tuple[str, str]:
    """Pick the best `.whl` asset URL and filename from GitHub release assets."""
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "")
        url = str(asset.get("browser_download_url") or "")
        if name.endswith(".whl") and ("skydive_ollama" in name or "stratos" in name.lower()) and url:
            return url, name
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "")
        url = str(asset.get("browser_download_url") or "")
        if name.endswith(".whl") and url:
            return url, name
    return "", ""


class AutoUpdater:
    """Checks GitHub Releases (or a custom JSON manifest) and upgrades STRATOS in place."""

    def __init__(
        self,
        config: UpdateConfig,
        current_version: str = __version__,
        timeout_s: float = 12.0,
        transport: httpx.BaseTransport | None = None,
        python_executable: str | None = None,
        git_checkout_dir: Path | None = None,
        detect_git: bool = True,
    ) -> None:
        self.config = config
        self.current_version = normalize_version(current_version)
        self.timeout_s = timeout_s
        self.python_executable = python_executable or sys.executable
        self._git_checkout_dir = (
            git_checkout_dir
            if git_checkout_dir is not None
            else (detect_git_checkout() if detect_git else None)
        )
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=5.0, read=timeout_s, write=10.0, pool=5.0),
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": f"STRATOS/{self.current_version}",
            },
            follow_redirects=True,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> AutoUpdater:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def should_check(self, now: float | None = None) -> bool:
        """Return True if an automatic background check is due."""
        if not self.config.enabled or not self.config.check_on_startup:
            return False
        ts = time.time() if now is None else now
        interval_s = max(1800.0, self.config.check_interval_hours * 3600.0)
        return (ts - self.config.last_checked_at) >= interval_s

    def check_for_updates(self, force: bool = False) -> UpdateInfo:
        """Query the configured manifest URL, GitHub main branch, or GitHub Releases for a newer version."""
        manifest = self.config.manifest_url.strip()
        if manifest:
            info = self._check_manifest(manifest)
        elif self.config.channel == "main":
            info = self._check_github_main()
        else:
            info = self._check_github_releases()

        if not force and info.available and self.config.skipped_version:
            skipped = normalize_version(self.config.skipped_version)
            if skipped in (
                normalize_version(info.latest_version),
                info.commit_sha[:7] if info.commit_sha else "",
                info.commit_sha,
            ):
                info.skipped = True
        return info

    def _check_github_main(self) -> UpdateInfo:
        """Check latest commit on the repository's `main` branch for bleeding-edge updates."""
        repo = self.config.repo.strip().strip("/")
        if not repo or "/" not in repo:
            return UpdateInfo(
                current_version=self.current_version,
                latest_version=self.current_version,
                tag_name="main",
                available=False,
                error=f"Invalid GitHub repository '{repo}'.",
            )
        api_url = f"https://api.github.com/repos/{repo}/commits/main"
        try:
            resp = self._client.get(api_url)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return UpdateInfo(
                current_version=self.current_version,
                latest_version=self.current_version,
                tag_name="main",
                available=False,
                error=str(exc),
            )

        sha = str(data.get("sha") or "").strip()
        short_sha = sha[:7]
        commit = data.get("commit") if isinstance(data.get("commit"), dict) else {}
        message = str(commit.get("message") or "").strip()
        committer = commit.get("committer") if isinstance(commit.get("committer"), dict) else {}
        published_at = str(committer.get("date") or "")
        installed = self.config.installed_commit.strip()
        available = bool(sha) and (not installed or not sha.startswith(installed))

        if self._git_checkout_dir is not None:
            install_target = str(self._git_checkout_dir)
            install_kind: InstallKind = "git"
        else:
            install_target = f"https://github.com/{repo}/archive/refs/heads/main.tar.gz"
            install_kind = "archive"

        return UpdateInfo(
            current_version=self.current_version,
            latest_version=f"{self.current_version}+{short_sha}" if short_sha else self.current_version,
            tag_name="main",
            available=available,
            install_target=install_target,
            install_kind=install_kind,
            release_url=str(data.get("html_url") or f"https://github.com/{repo}/commits/main"),
            release_notes=message,
            published_at=published_at,
            commit_sha=sha,
        )

    def _check_manifest(self, url: str) -> UpdateInfo:
        if not is_safe_update_url(url):
            return UpdateInfo(
                current_version=self.current_version,
                latest_version=self.current_version,
                tag_name=f"v{self.current_version}",
                available=False,
                error=f"Refusing non-HTTPS update manifest URL: {url}",
            )
        try:
            resp = self._client.get(url)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return UpdateInfo(
                current_version=self.current_version,
                latest_version=self.current_version,
                tag_name=f"v{self.current_version}",
                available=False,
                error=str(exc),
            )

        raw_ver = str(data.get("version") or data.get("tag_name") or "").strip()
        latest = normalize_version(raw_ver) if raw_ver else self.current_version
        tag = str(data.get("tag_name") or f"v{latest}")
        wheel_url = str(data.get("wheel_url") or "").strip()
        archive_url = str(data.get("archive_url") or data.get("tarball_url") or "").strip()
        install_target = wheel_url or archive_url
        install_kind: InstallKind = (
            "wheel" if wheel_url else "archive" if archive_url else "unknown"
        )
        return UpdateInfo(
            current_version=self.current_version,
            latest_version=latest,
            tag_name=tag,
            available=is_newer_version(latest, self.current_version),
            install_target=install_target,
            install_kind=install_kind,
            release_url=str(data.get("release_url") or url),
            release_notes=str(data.get("release_notes") or data.get("body") or "").strip(),
            published_at=str(data.get("published_at") or ""),
            asset_name=Path(urlparse(wheel_url).path).name if wheel_url else "",
            prerelease=bool(data.get("prerelease", False)),
        )

    def _check_github_releases(self) -> UpdateInfo:
        repo = self.config.repo.strip().strip("/")
        if not repo or "/" not in repo:
            return UpdateInfo(
                current_version=self.current_version,
                latest_version=self.current_version,
                tag_name=f"v{self.current_version}",
                available=False,
                error=f"Invalid GitHub repository '{repo}'.",
            )

        api_base = f"https://api.github.com/repos/{repo}"
        release: dict[str, Any] | None = None

        try:
            if self.config.include_prereleases:
                resp = self._client.get(f"{api_base}/releases", params={"per_page": 10})
                if resp.status_code == 200:
                    releases = [r for r in resp.json() if isinstance(r, dict) and not r.get("draft")]
                    if releases:
                        release = max(
                            releases,
                            key=lambda r: parse_version(str(r.get("tag_name") or "")),
                        )
            else:
                resp = self._client.get(f"{api_base}/releases/latest")
                if resp.status_code == 200:
                    release = resp.json()
                elif resp.status_code == 404:
                    # Fallback to tags if no formal GitHub release exists yet.
                    return self._check_github_tags(repo, api_base)
                else:
                    resp.raise_for_status()
        except Exception as exc:
            return UpdateInfo(
                current_version=self.current_version,
                latest_version=self.current_version,
                tag_name=f"v{self.current_version}",
                available=False,
                error=str(exc),
            )

        if not isinstance(release, dict):
            return self._check_github_tags(repo, api_base)

        tag_name = str(release.get("tag_name") or "").strip()
        latest = normalize_version(tag_name) if tag_name else self.current_version
        assets = release.get("assets") if isinstance(release.get("assets"), list) else []
        wheel_url, asset_name = _select_wheel_asset(assets)
        archive_url = (
            f"https://github.com/{repo}/archive/refs/tags/{tag_name}.tar.gz"
            if tag_name
            else str(release.get("tarball_url") or "")
        )

        if self._git_checkout_dir is not None:
            install_target = str(self._git_checkout_dir)
            install_kind: InstallKind = "git"
        elif wheel_url:
            install_target = wheel_url
            install_kind = "wheel"
        elif archive_url:
            install_target = archive_url
            install_kind = "archive"
        else:
            install_target = ""
            install_kind = "unknown"

        return UpdateInfo(
            current_version=self.current_version,
            latest_version=latest,
            tag_name=tag_name or f"v{latest}",
            available=is_newer_version(latest, self.current_version),
            install_target=install_target,
            install_kind=install_kind,
            release_url=str(release.get("html_url") or f"https://github.com/{repo}/releases"),
            release_notes=str(release.get("body") or "").strip(),
            published_at=str(release.get("published_at") or ""),
            asset_name=asset_name,
            prerelease=bool(release.get("prerelease", False)),
        )

    def _check_github_tags(self, repo: str, api_base: str) -> UpdateInfo:
        try:
            resp = self._client.get(f"{api_base}/tags", params={"per_page": 20})
            resp.raise_for_status()
            tags = [t for t in resp.json() if isinstance(t, dict) and t.get("name")]
        except Exception as exc:
            return UpdateInfo(
                current_version=self.current_version,
                latest_version=self.current_version,
                tag_name=f"v{self.current_version}",
                available=False,
                error=str(exc),
            )

        if not tags:
            return UpdateInfo(
                current_version=self.current_version,
                latest_version=self.current_version,
                tag_name=f"v{self.current_version}",
                available=False,
            )

        filtered = []
        for t in tags:
            name = str(t["name"])
            parsed = parse_version(name)
            if parsed == (0, 0, 0, -99, 0, 0):
                continue
            if not self.config.include_prereleases and parsed[3] < 0:
                continue
            filtered.append((parsed, name))

        if not filtered:
            return UpdateInfo(
                current_version=self.current_version,
                latest_version=self.current_version,
                tag_name=f"v{self.current_version}",
                available=False,
            )

        best_parsed, best_tag = max(filtered, key=lambda item: item[0])
        latest = normalize_version(best_tag)
        if self._git_checkout_dir is not None:
            install_target = str(self._git_checkout_dir)
            install_kind: InstallKind = "git"
        else:
            install_target = f"https://github.com/{repo}/archive/refs/tags/{best_tag}.tar.gz"
            install_kind = "archive"

        return UpdateInfo(
            current_version=self.current_version,
            latest_version=latest,
            tag_name=best_tag,
            available=is_newer_version(latest, self.current_version),
            install_target=install_target,
            install_kind=install_kind,
            release_url=f"https://github.com/{repo}/releases/tag/{best_tag}",
            prerelease=best_parsed[3] < 0,
        )

    def install_update(
        self,
        info: UpdateInfo,
        on_progress: Callable[[str], None] | None = None,
    ) -> UpdateResult:
        """Install the specified update via git pull (editable checkout) or pip upgrade."""
        report = on_progress or (lambda _msg: None)

        if not info.available:
            return UpdateResult(
                success=True,
                message=f"Already running latest version (v{self.current_version}).",
                new_version=self.current_version,
                restart_required=False,
            )

        if info.install_kind == "git" and self._git_checkout_dir is not None:
            return self._install_via_git(self._git_checkout_dir, info, report)

        if getattr(sys, "frozen", False):
            return UpdateResult(
                success=False,
                message=(
                    f"Standalone desktop build detected. Download v{info.latest_version} from "
                    f"{info.release_url or 'GitHub Releases'}."
                ),
            )

        target = info.install_target.strip()
        if not target or not is_safe_update_url(target):
            return UpdateResult(
                success=False,
                message=f"No safe HTTPS download package available for v{info.latest_version}.",
            )

        report(f"Downloading & installing STRATOS v{info.latest_version}...")
        cmd = [
            self.python_executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--no-input",
            target,
        ]
        logger.info("Running auto-update command: %s", " ".join(cmd))
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300.0,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return UpdateResult(
                success=False,
                message="Update installation timed out after 5 minutes.",
            )
        except Exception as exc:
            return UpdateResult(success=False, message=f"Failed to launch pip: {exc}")

        if proc.returncode == 0:
            report(f"STRATOS v{info.latest_version} installed.")
            return UpdateResult(
                success=True,
                message=f"Updated STRATOS to v{info.latest_version}. Restart to apply.",
                new_version=info.latest_version,
                restart_required=True,
            )

        stderr = (proc.stderr or proc.stdout or "").strip()
        # On Windows, a running stratos.exe entry-point script can be file-locked by pip.
        if os.name == "nt" and any(
            hint in stderr.lower()
            for hint in (
                "winerror 5",
                "winerror 32",
                "access is denied",
                "being used by another process",
                "permissionerror",
                "could not install packages due to an oserror",
            )
        ):
            staged = self._stage_windows_deferred_update(target)
            if staged:
                return UpdateResult(
                    success=True,
                    message=f"Prepared update to v{info.latest_version}. Restarting to finish install...",
                    new_version=info.latest_version,
                    restart_required=True,
                    deferred_restart=True,
                )

        return UpdateResult(
            success=False,
            message=f"pip install failed (exit {proc.returncode}): {stderr[-280:]}",
        )

    def _install_via_git(
        self,
        repo_dir: Path,
        info: UpdateInfo,
        report: Callable[[str], None],
    ) -> UpdateResult:
        """Safely fast-forward a clean local Git editable checkout and refresh package metadata."""
        try:
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            if status.returncode != 0:
                return UpdateResult(
                    success=False,
                    message=f"Unable to inspect Git checkout: {(status.stderr or '').strip()[:200]}",
                )
            if status.stdout.strip():
                return UpdateResult(
                    success=False,
                    message=(
                        "Skipped auto-update because your local Git checkout has uncommitted changes. "
                        "Commit or stash your changes first, then pull manually."
                    ),
                )

            report(f"Pulling STRATOS {info.tag_name} via Git...")
            pull = subprocess.run(
                ["git", "pull", "--ff-only"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=60.0,
                check=False,
            )
            if pull.returncode != 0:
                err = (pull.stderr or pull.stdout or "").strip()
                return UpdateResult(
                    success=False,
                    message=f"git pull --ff-only failed: {err[-240:]}",
                )

            report("Refreshing editable Python install...")
            pip_res = subprocess.run(
                [self.python_executable, "-m", "pip", "install", "--no-input", "-e", str(repo_dir)],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=300.0,
                check=False,
            )
            if pip_res.returncode != 0:
                err = (pip_res.stderr or pip_res.stdout or "").strip()
                return UpdateResult(
                    success=False,
                    message=f"Editable reinstall failed: {err[-240:]}",
                )
        except Exception as exc:
            return UpdateResult(success=False, message=f"Git update failed: {exc}")

        return UpdateResult(
            success=True,
            message=f"Updated local checkout to v{info.latest_version}. Restart to apply.",
            new_version=info.latest_version,
            restart_required=True,
        )

    def _stage_windows_deferred_update(self, target_url: str) -> bool:
        """Spawn a detached Windows batch helper that installs once STRATOS exits and relaunches."""
        try:
            script_path = Path(tempfile.gettempdir()) / f"stratos_update_{os.getpid()}.cmd"
            py_exe = self.python_executable
            pyw_candidate = Path(py_exe).with_name("pythonw.exe")
            relaunch_exe = str(pyw_candidate) if pyw_candidate.is_file() else py_exe
            pid = os.getpid()
            script = (
                "@echo off\r\n"
                ":waitloop\r\n"
                f'tasklist /FI "PID eq {pid}" 2>NUL | find /I "{pid}" >NUL\r\n'
                "if %ERRORLEVEL%==0 (\r\n"
                "  timeout /t 1 /nobreak >NUL\r\n"
                "  goto waitloop\r\n"
                ")\r\n"
                f'"{py_exe}" -m pip install --upgrade --no-input "{target_url}"\r\n'
                f'start "" "{relaunch_exe}" -m skydive_ollama.cli\r\n'
                'del "%~f0"\r\n'
            )
            script_path.write_text(script, encoding="utf-8")
            creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
            subprocess.Popen(
                ["cmd.exe", "/c", str(script_path)],
                creationflags=creationflags,
                close_fds=True,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to stage Windows deferred update: %s", exc)
            return False


def restart_application(argv: list[str] | None = None) -> None:
    """Relaunch STRATOS in-place so newly installed code takes effect."""
    args = list(sys.argv[1:] if argv is None else argv)
    # Avoid looping on one-shot CLI flags
    args = [
        a
        for a in args
        if a not in ("--update", "--check-update", "--install-app", "--uninstall-app")
    ]
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, *args]
    else:
        exe = sys.executable
        if os.name == "nt":
            pyw = Path(exe).with_name("pythonw.exe")
            if pyw.is_file():
                exe = str(pyw)
        cmd = [exe, "-m", "skydive_ollama.cli", *args]
    if os.name == "nt":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        subprocess.Popen(cmd, creationflags=creationflags, close_fds=True)
        os._exit(0)
    os.execv(cmd[0], cmd)
