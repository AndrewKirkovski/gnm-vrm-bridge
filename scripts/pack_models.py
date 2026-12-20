"""Build the separate offline archive without any user files."""

import sys
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from bridge.models import FILES, ROOT, ensure  # noqa: E402

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    ensure(folder)
    path = PROJECT / "dist/GNM-Models-v4.zip"
    path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as pack:
        for name in FILES:
            pack.write(folder / (name + ".tflite"), name + ".tflite")
        pack.write(ROOT / "models.json", "models.json")
        pack.write(PROJECT / "LICENSE", "LICENSE")
        pack.writestr(
            "NOTICE.txt",
            "Google GNM v4 model weights from Google, licensed under Apache 2.0. See models.json for original URLs. Unmodified.\n",
        )
    print(path.name, path.stat().st_size)
