"""Build the portable Windows release. Run from a locked 3.12 environment."""

import hashlib
import importlib.metadata as md
import platform
import shutil
import sys
import zipfile
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
NAME = "GNM-VRM-Bridge"
APP = DIST / NAME


def build():
    if (
        sys.version_info[:2] != (3, 12)
        or sys.platform != "win32"
        or platform.machine().lower() != "amd64"
    ):
        raise RuntimeError("Use x64 Python 3.12 on Windows")
    PyInstaller.__main__.run(
        [
            "--name",
            NAME,
            "--windowed",
            "--onedir",
            "--noconfirm",
            "--specpath",
            str(ROOT / "build"),
            "--distpath",
            str(DIST),
            "--collect-binaries",
            "onnxruntime",
            "--collect-binaries",
            "ai_edge_litert",
            "--add-data",
            str(ROOT / "src/bridge/*.json") + ":bridge",
            "--add-data",
            str(ROOT / "src/bridge/*.onnx") + ":bridge",
            "--add-data",
            str(ROOT / "src/bridge/profiles") + ":bridge/profiles",
            "--exclude-module",
            "onnx",
            "--exclude-module",
            "tflite",
            "--exclude-module",
            "IPython",
            "--exclude-module",
            "matplotlib",
            "--exclude-module",
            "pytest",
            str(ROOT / "src/main.py"),
        ]
    )


def licenses():
    out = APP / "licenses"
    out.mkdir(exist_ok=True)
    for name in (
        "numpy",
        "opencv-python-headless",
        "ai-edge-litert",
        "onnxruntime-directml",
        "pyinstaller",
        "python-osc",
        "flatbuffers",
        "ml-dtypes",
        "protobuf",
        "sympy",
        "mpmath",
        "packaging",
        "typing-extensions",
        "pillow",
        "tqdm",
        "colorama",
        "backports-strenum",
        "setuptools",
    ):
        dist = md.distribution(name)
        if name == "python-osc":
            (out / "python-osc.txt").write_text(dist.metadata["License"], encoding="utf-8")
        for file in dist.files or []:
            if file.name.upper().startswith(
                ("LICENSE", "LICENCE", "COPYING", "NOTICE", "THIRDPARTYNOTICES", "COPYRIGHT")
            ):
                dest = out / name / str(file).replace("/", "_")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file.locate(), dest)
    for path in [
        Path(sys.base_prefix) / "LICENSE.txt",
        Path(sys.base_prefix) / "tcl/tcl8.6/license.terms",
        Path(sys.base_prefix) / "tcl/tk8.6/license.terms",
    ]:
        if path.exists():
            shutil.copyfile(
                path,
                out / (("Python" if path.suffix == ".txt" else path.parent.name) + "-license.txt"),
            )


def package():
    licenses()
    for name in (
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "README.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
    ):
        shutil.copyfile(ROOT / name, APP / name)
    shutil.copytree(ROOT / "docs", APP / "docs", dirs_exist_ok=True)
    shutil.copytree(ROOT / "src/bridge/profiles", APP / "profiles", dirs_exist_ok=True)
    archive = DIST / (NAME + "-win-x64.zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for path in sorted(APP.rglob("*")):
            if path.is_file():
                if (
                    path.suffix.lower() in (".vrm", ".tflite", ".log", ".env")
                    or path.name == "settings.json"
                ):
                    raise RuntimeError(f"Unexpected package entry {path.name}")
                z.write(path, path.relative_to(DIST))
    paths = [archive, DIST / "GNM-Models-v4.zip"]
    with (DIST / "SHA256SUMS.txt").open("w", encoding="utf-8", newline="\n") as checks:
        for path in paths:
            if path.exists():
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                print(digest, path.name, path.stat().st_size)
                checks.write(f"{digest}  {path.name}\n")


if __name__ == "__main__":
    if "--package-only" not in sys.argv:
        build()
    if "--build-only" not in sys.argv:
        package()
