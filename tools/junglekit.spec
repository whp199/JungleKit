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
assert "junglekit.scenes.jetski" in hiddenimports, f"missing jetski scene module: {hiddenimports}"
assert "junglekit.audio.winmm" in hiddenimports, f"missing audio modules: {hiddenimports}"
# the bank finds a builder by its name at run time ("sampkeys:phrase"): nothing imports these modules by name
assert {"junglekit.audio.sampler", "junglekit.audio.sampkeys", "junglekit.audio.cuts"} <= set(hiddenimports), \
    f"missing sampled-sound modules: {hiddenimports}"

SAMPLES = ROOT / "junglekit" / "audio" / "samples"
SAMPLES_DEST = "junglekit/audio/samples"

datas = [
    (str(ROOT / "junglekit" / "companions"), "junglekit/companions"),
    # sample packs (junglekit/audio/sampler.py reads them beside its own file): recordings, lists, licences.
    # A folder given as a source is taken with everything under it.
    (str(SAMPLES), SAMPLES_DEST),
]

# The sample packs must really go into the bundle.  The app runs without them, and with a pack that has a
# file missing or altered, by playing the modelled percussion, drum kit and tine piano: a build that lost
# them would not show it.
from junglekit.audio import breakbeat, sampkeys, sampler

PACKS = ("worldperc", "vkit", "wurli", "sung", "dubcuts", "lines")
sample_files = sorted(p.relative_to(SAMPLES).as_posix() for p in SAMPLES.rglob("*") if p.is_file())
for name in PACKS:
    assert (SAMPLES / name / "index.json").is_file(), f"no sample pack at {SAMPLES / name}"
assert "LICENSES.md" in sample_files, f"{SAMPLES / 'LICENSES.md'} is missing: the packs' licences must ship"
assert Path(sampler.ROOT).resolve() == SAMPLES.resolve() and (str(SAMPLES), SAMPLES_DEST) in datas, \
    f"the sampler reads {sampler.ROOT}; datas must put {SAMPLES} at {SAMPLES_DEST}"
assert sampler.manifest() and not sampler.damaged(), \
    f"sample packs with a missing or altered file: {sampler.damaged() or 'no pack is listed at all'}"
assert all(sampler.pack(kind) for kind in ("singer", "shout", "vinyl", "line")), "missing vocal or vinyl recordings"
assert breakbeat.kit_digest("vkit") and sampkeys.digest("wurli"), \
    "the recorded kit (vkit) or the recorded electric piano (wurli) cannot be asked for: see their index.json"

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
# what the analysis took, file by file: every index, recording and licence under the samples folder
bundled = {str(entry[0]).replace("\\", "/") for entry in a.datas}
lost = [name for name in sample_files if f"{SAMPLES_DEST}/{name}" not in bundled]
assert not lost, f"{len(lost)} of {len(sample_files)} sample files are not in the bundle: {lost[:6]}"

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
