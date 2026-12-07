# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for building standalone JungleKit.exe on Windows.

from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parent

hiddenimports = sorted(
    set(collect_submodules("junglekit"))
    | {"tomllib", "ctypes", "ctypes.wintypes"}
)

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
