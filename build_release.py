"""在 Windows 上构建发布版：PyInstaller 打包 + zip 压缩包。
用法: py -3 build_release.py
产物: release/AttitudeLab-GCS-v1.0.0-win64.zip
"""
import shutil, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = "1.0.0"
NAME = f"AttitudeLab-GCS-v{VERSION}-win64"

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyinstaller"])
subprocess.check_call([
    sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
    "--windowed", "--name", "AttitudeLab-GCS",
    "--hidden-import", "pymavlink.dialects.v20.ardupilotmega",
    "--hidden-import", "serial.tools.list_ports",
    str(ROOT / "main.py"),
], cwd=ROOT)

dist = ROOT / "dist" / "AttitudeLab-GCS"
for extra in ("README.md", "LICENSE"):
    shutil.copy(ROOT / extra, dist / extra)
(dist / "data").mkdir(exist_ok=True)
(dist / "results").mkdir(exist_ok=True)

out = ROOT / "release" / f"{NAME}.zip"
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in dist.rglob("*"):
        if f.is_file():
            z.write(f, Path(NAME) / f.relative_to(dist))
print("OK:", out, out.stat().st_size // 1048576, "MB")
