"""Install/uninstall a native desktop launcher (menu entry, app bundle, or shortcut) for STRATOS."""

from __future__ import annotations

import os
import shlex
import stat
import subprocess
import sys
from pathlib import Path

APP_NAME = "STRATOS"
APP_ID = "stratos"


def _home() -> Path:
    return Path(os.environ.get("HOME") or os.environ.get("USERPROFILE") or Path.home())


def launch_command() -> list[str]:
    """Command that launches STRATOS using the interpreter of the current install."""
    exe = sys.executable
    if os.name == "nt":
        pythonw = Path(exe).with_name("pythonw.exe")
        if pythonw.exists():
            exe = str(pythonw)
    return [exe, "-m", "skydive_ollama.cli"]


def write_icon(path: Path, size: int = 256) -> Path:
    """Render a simple STRATOS icon (sky-blue ring and core) to a PNG."""
    from PIL import Image, ImageDraw

    bundled = Path(__file__).parent / "assets" / "stratos.png"
    if bundled.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.open(bundled).convert("RGBA").resize((size, size), Image.LANCZOS).save(path, "PNG")
        return path

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = size // 16
    d.ellipse((pad, pad, size - pad, size - pad), fill=(11, 18, 32, 255))
    ring = size // 10
    d.ellipse((pad, pad, size - pad, size - pad), outline=(56, 189, 248, 255), width=ring // 2)
    c = size // 2
    r = size // 5
    d.ellipse((c - r, c - r, c + r, c + r), fill=(56, 189, 248, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "PNG")
    return path


def write_ico(path: Path) -> Path:
    """Write a multi-size Windows .ico from the STRATOS logo."""
    from PIL import Image

    tmp = write_icon(path.with_suffix(".png"), 256)
    Image.open(tmp).save(
        path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    )
    return path


def _linux_paths(home: Path) -> tuple[Path, Path]:
    return (
        home / ".local/share/applications" / f"{APP_ID}.desktop",
        home / ".local/share/icons" / f"{APP_ID}.png",
    )


def install_desktop_app(home: Path | None = None, platform: str | None = None) -> list[Path]:
    """Create the launcher for the current platform. Returns created paths."""
    home = home or _home()
    platform = platform or sys.platform
    cmd = launch_command()
    if platform.startswith("linux"):
        desktop, icon = _linux_paths(home)
        write_icon(icon)
        desktop.parent.mkdir(parents=True, exist_ok=True)
        desktop.write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            f"Name={APP_NAME}\n"
            "Comment=Real-time desktop computer-use and teaching overlay agent\n"
            f"Exec={' '.join(shlex.quote(c) for c in cmd)}\n"
            f"Icon={icon}\n"
            "Terminal=false\n"
            "Categories=Utility;Education;\n"
            f"StartupWMClass={APP_NAME}\n",
            encoding="utf-8",
        )
        desktop.chmod(desktop.stat().st_mode | stat.S_IXUSR)
        return [desktop, icon]
    if platform == "darwin":
        app = home / "Applications" / f"{APP_NAME}.app"
        macos = app / "Contents/MacOS"
        res = app / "Contents/Resources"
        macos.mkdir(parents=True, exist_ok=True)
        res.mkdir(parents=True, exist_ok=True)
        icon = write_icon(res / f"{APP_ID}.png")
        launcher = macos / APP_ID
        launcher.write_text(
            "#!/bin/bash\nexec " + " ".join(shlex.quote(c) for c in cmd) + "\n", encoding="utf-8"
        )
        launcher.chmod(0o755)
        (app / "Contents/Info.plist").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<plist version="1.0"><dict>\n'
            f"<key>CFBundleName</key><string>{APP_NAME}</string>\n"
            f"<key>CFBundleExecutable</key><string>{APP_ID}</string>\n"
            f"<key>CFBundleIdentifier</key><string>com.dillyai.{APP_ID}</string>\n"
            "<key>CFBundlePackageType</key><string>APPL</string>\n"
            "<key>LSUIElement</key><false/>\n"
            "</dict></plist>\n",
            encoding="utf-8",
        )
        return [app, icon]
    # Windows: Start Menu shortcut via PowerShell
    appdata = Path(os.environ.get("APPDATA") or home / "AppData/Roaming")
    lnk = appdata / "Microsoft/Windows/Start Menu/Programs" / f"{APP_NAME}.lnk"
    lnk.parent.mkdir(parents=True, exist_ok=True)
    ico = home / ".dilly-ai" / "stratos" / "stratos.ico"
    ico.parent.mkdir(parents=True, exist_ok=True)
    write_ico(ico)
    ps = (
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{}');"
        "$s.TargetPath='{}';$s.Arguments='-m skydive_ollama.cli';"
        "$s.IconLocation='{}';$s.Description='STRATOS';$s.Save()"
    ).format(
        str(lnk).replace("'", "''"),
        cmd[0].replace("'", "''"),
        str(ico).replace("'", "''"),
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    return [lnk]


def uninstall_desktop_app(home: Path | None = None, platform: str | None = None) -> list[Path]:
    """Remove launcher files. Returns the paths that were removed."""
    import shutil

    home = home or _home()
    platform = platform or sys.platform
    if platform.startswith("linux"):
        targets = list(_linux_paths(home))
    elif platform == "darwin":
        targets = [home / "Applications" / f"{APP_NAME}.app"]
    else:
        appdata = Path(os.environ.get("APPDATA") or home / "AppData/Roaming")
        targets = [appdata / "Microsoft/Windows/Start Menu/Programs" / f"{APP_NAME}.lnk"]
    removed = []
    for t in targets:
        if t.is_dir():
            shutil.rmtree(t, ignore_errors=True)
            removed.append(t)
        elif t.exists():
            t.unlink()
            removed.append(t)
    return removed
