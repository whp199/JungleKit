# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for building standalone JungleKit.exe on Windows.

import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyInstaller.utils.hooks import collect_submodules

pkg_modules = set(collect_submodules("junglekit"))
pkg_root = ROOT / "junglekit"
for py in pkg_root.rglob("*.py"):
    rel = py.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    if parts:
        pkg_modules.add(".".join(parts))

hiddenimports = sorted(pkg_modules | {"tomllib", "ctypes", "ctypes.wintypes"})
assert "junglekit.scenes.christmas" in hiddenimports, f"missing scene modules: {hiddenimports}"
assert "junglekit.audio.winmm" in hiddenimports, f"missing audio modules: {hiddenimports}"

datas = [
    (str(ROOT / "junglekit" / "companions"), "junglekit/companions"),
]

excludes = [
    "tkinter",
    "_tkinter",
    "unittest",
    "test",
    "pydoc",
    "doctest",
    "matplotlib",
    "scipy",
    "PIL",
    "pytest",
]

a = Analysis(
    [str(ROOT / "tools" / "win_entry.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="JungleKit",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
