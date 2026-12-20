"""Download pinned upstream weights or import a completely offline model pack."""

import hashlib
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
FILES = json.loads((ROOT / "models.json").read_text("utf-8"))
HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GNM-VRM-Bridge"


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]


def install(stream, path, spec, report):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        digest = hashlib.sha256()
        with temp.open("wb") as file:
            while chunk := stream.read(1024 * 1024):
                if file.tell() + len(chunk) > spec["size"]:
                    raise ValueError(f"Oversized download for {path.name}")
                file.write(chunk)
                digest.update(chunk)
                report(f"{path.stem.upper()}   {file.tell() / spec['size']:.0%}")
            if file.tell() != spec["size"] or digest.hexdigest() != spec["sha256"]:
                raise ValueError(f"Checksum mismatch for {path.name}. Retry setup.")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def ensure(folder, report=print, *, download=False, archive=None):
    folder.mkdir(parents=True, exist_ok=True)
    for name, spec in FILES.items():
        path = folder / (name + ".tflite")
        report("Checking " + name.upper())
        if valid(path, spec):
            continue
        if archive:
            with zipfile.ZipFile(archive) as pack, pack.open(path.name) as src:
                install(src, path, spec, report)
        elif download:
            with urllib.request.urlopen(spec["url"], timeout=120) as src:
                install(src, path, spec, report)
        else:
            raise ValueError(f"Missing or damaged {name}. Run Download or Import ZIP.")
    report("All three models verified")
