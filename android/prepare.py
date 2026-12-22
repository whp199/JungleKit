#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage what the Android app carries besides its Java code: Python, NumPy, JungleKit and two small native files.

    python3 prepare.py [arm64] [x86_64]        # both when none is named

Downloads go to .work/dl (checked against the SHA-256 below), the result to build/stage/<flavor>. Needs
Python 3.14, the version that runs on the phone, because the modules are compiled here; and the Android NDK.
"""

import compileall
import hashlib
import os
import py_compile
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WORK = HERE / ".work"
API = 26
PY = "3.14"
PY_FULL = "3.14.11"
NUMPY = "2.6.0rc1"
PY_URL = f"https://www.python.org/ftp/python/{PY_FULL}/"

ABIS = {
    "arm64": {
        "abi": "arm64-v8a", "triple": "aarch64-linux-android",
        "python": (f"python-{PY_FULL}-aarch64-linux-android.tar.gz",
                   "7d4ee7897a964d7045a4f0938d19491583a5e747165d69ad25dfa038189e8ab4"),
        "numpy": (f"numpy-{NUMPY}-cp314-cp314-android_24_arm64_v8a.whl", "99dbf744bb76b49722dd50f2b8b7137e5f683a37a4653c3e6771ae4a8e93a104", "https://files.pythonhosted.org/packages/e9/38/f7abab5f5a48866da203ab54b8426da301446899eb43068c2fb00d7321c6/numpy-2.6.0rc1-cp314-cp314-android_24_arm64_v8a.whl"),
    },
    "x86_64": {
        "abi": "x86_64", "triple": "x86_64-linux-android",
        "python": (f"python-{PY_FULL}-x86_64-linux-android.tar.gz",
                   "01b813a6500a0408a5294883dec293ccd8aff1c8a906e4701aa097176c4b0cd0"),
        "numpy": (f"numpy-{NUMPY}-cp314-cp314-android_24_x86_64.whl", "d6a575413ed77e682fb75c25d70d8c9fc6e1fd7959de9397c553319914f2e0d0", "https://files.pythonhosted.org/packages/7e/81/cb10e05998c953f04ae620f48082d0d28400d5358032bd1e48d42ef48503/numpy-2.6.0rc1-cp314-cp314-android_24_x86_64.whl"),
    },
}

# Parts of the standard library that JungleKit never loads.
DROP_DIRS = {"test", "tests", "idlelib", "ensurepip", "pydoc_data", "tkinter", "turtledemo", "venv", "sqlite3",
             "__pycache__", "lib2to3", "site-packages", f"config-{PY}-aarch64-linux-android",
             f"config-{PY}-x86_64-linux-android"}
DROP_EXT = ("_test", "_xxtest", "xx", "_ssl", "_hashlib", "_sqlite3", "_codecs_", "_multibytecodec", "_ctypes_test")


def fetch(name: str, sha: str, url: str) -> Path:
    path = WORK / "dl" / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", name)
        with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha:
        sys.exit(f"{path}: SHA-256 is {got}, not {sha}")
    return path


def ndk_bin() -> Path:
    sdk = Path(os.environ.get("ANDROID_HOME") or Path.home() / "Android" / "Sdk")
    found = sorted((sdk / "ndk").glob("*/toolchains/llvm/prebuilt/linux-x86_64/bin"),
                   key=lambda p: [int(x) for x in p.relative_to(sdk / "ndk").parts[0].split(".")])
    if not found:
        sys.exit(f"no Android NDK under {sdk / 'ndk'}")
    return found[-1]


def tracked() -> list[Path]:
    """JungleKit's own files, as git lists them: no caches, no scratch."""
    out = subprocess.run(["git", "-C", REPO, "ls-files", "-z", "junglekit"], check=True, capture_output=True).stdout
    return [REPO / n for n in out.decode().split("\0") if n and (REPO / n).is_file()]


def stage(flavor: str) -> None:
    a = ABIS[flavor]
    bin_ = ndk_bin()
    out = HERE / "build" / "stage" / flavor
    shutil.rmtree(out, ignore_errors=True)
    libs, assets, tree = out / "jniLibs" / a["abi"], out / "assets", out / "tree"
    for d in (libs, assets, tree):
        d.mkdir(parents=True)

    src = out / "src"
    with tarfile.open(fetch(*a["python"], PY_URL + a["python"][0])) as t:
        t.extractall(src, filter="data")
    prefix = src / "prefix"
    stdlib = tree / "lib" / f"python{PY}"
    shutil.copytree(prefix / "lib" / f"python{PY}", stdlib,
                    ignore=lambda d, names: [n for n in names if n in DROP_DIRS or
                                             (d.endswith("lib-dynload") and n.startswith(DROP_EXT))])
    site = stdlib / "site-packages"
    with zipfile.ZipFile(fetch(*a["numpy"])) as z:
        z.extractall(site)
    for d in [p for p in site.rglob("tests") if p.is_dir()]:
        shutil.rmtree(d)
    for p in [*site.rglob("*.pyi"), *site.rglob("*.a"), *site.rglob("*.h")]:
        p.unlink()
    # Python for Android is built without these two modules (the system has no named semaphores and no shm_open),
    # yet its own multiprocessing imports them to fork a process. JungleKit uses forks and pipes only.
    (site / "_multiprocessing.py").write_text('"Empty: see prepare.py."\n')
    (site / "_posixshmem.py").write_text('"No shared memory by name: see prepare.py."\n\n\n'
                                         'def shm_unlink(name):\n    raise OSError(38, "not on Android", name)\n')
    for p in tracked():
        dst = tree / "app" / p.relative_to(REPO)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
    shutil.copyfile(REPO / "LICENSE", tree / "app" / "LICENSE")

    # native: the interpreter's library, the program that starts it, the terminal's helper
    shutil.copyfile(prefix / "lib" / f"libpython{PY}.so", libs / f"libpython{PY}.so")
    cc = [bin_ / f"{a['triple']}{API}-clang", "-O2", "-Wall", "-Wl,-z,max-page-size=16384"]
    cpp = HERE / "app" / "src" / "main" / "cpp"
    subprocess.run([*cc, "-fPIE", "-pie", cpp / "launcher.c", f"-I{prefix / 'include' / f'python{PY}'}",
                    f"-L{prefix / 'lib'}", f"-lpython{PY}", "-Wl,-rpath,$ORIGIN", "-o", libs / "libjunglekit.so"], check=True)
    subprocess.run([*cc, "-fPIC", "-shared", cpp / "termux.c", "-o", libs / "libtermux.so"], check=True)
    shutil.rmtree(src)
    for p in [*libs.glob("*.so"), *tree.rglob("*.so")]:
        p.chmod(0o755)
        subprocess.run([bin_ / "llvm-strip", "--strip-unneeded", p], check=True)

    # Compiled here, so that the first start does not compile a hundred thousand lines on the phone. The
    # sources stay: the sound bank reads them to know which sounds a new version changes.
    if not compileall.compile_dir(tree, quiet=1, stripdir=tree, workers=0,
                                  invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH):
        sys.exit("some modules did not compile")

    digest = hashlib.sha256()
    archive = assets / "runtime.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(p for p in tree.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(p.relative_to(tree).as_posix(), (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            data = p.read_bytes()
            digest.update(info.filename.encode() + b"\0" + hashlib.sha256(data).digest())
            z.writestr(info, data)
    (assets / "runtime.id").write_text(digest.hexdigest()[:16])
    size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
    shutil.rmtree(tree)
    print(f"{flavor}: {archive.stat().st_size / 1e6:.1f} MB packed, {size / 1e6:.1f} MB unpacked")


def main() -> None:
    if sys.version_info[:2] != (3, 14):
        sys.exit(f"run this with Python {PY}")
    names = sys.argv[1:] or list(ABIS)
    if set(names) - set(ABIS):
        sys.exit(__doc__)
    for name in names:
        stage(name)


if __name__ == "__main__":
    main()
