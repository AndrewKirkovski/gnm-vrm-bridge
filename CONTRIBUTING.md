# Build and test on Windows

Use x64 CPython 3.12 with Tcl/Tk. Run the commands from the repository root in PowerShell. A separate virtual environment keeps build tools out of your other projects.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m ruff check src scripts tests
.\.venv\Scripts\python.exe -m ruff format --check src scripts tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src\main.py --self-test
.\.venv\Scripts\python.exe src\main.py
```

To test inference without a receiver, run the commands below. The download needs about 1.91 GB. Substitute `--import-pack PATH` for `--download` to install offline. Only the last command opens the webcam.

```powershell
.\.venv\Scripts\python.exe src\main.py --models .local\tmp\models --download
.\.venv\Scripts\python.exe src\main.py --models .local\tmp\models --benchmark
.\.venv\Scripts\python.exe src\main.py --models .local\tmp\models --live-test 10 --camera 0 --port 39539
```

Add `--backend CPU` to compare against LiteRT. Add `--report PATH` to write the result as JSON. Live output distinguishes the number of captured frames from the number with accepted faces.

## Rebuild GPU graphs

The exporter only supports the exact weights in the manifest. Run `scripts\export_gmr.py` with the project Python and one input at a time, first `.local\tmp\models\gmr.tflite` and then `.local\tmp\models\glr.tflite`. Compare the generated ONNX files beside the inputs to the checked-in graphs under `src/bridge`. Check CPU and GPU predictions on identical inputs before changing a graph. Keep all weights outside Git.

## Package and publish

```powershell
.\.venv\Scripts\python.exe scripts\pack_models.py .local\tmp\models
.\.venv\Scripts\python.exe scripts\build.py
```

The first command is optional. It creates the separate offline archive. The second builds the desktop app and writes the application ZIP and checksums to `dist`. Extract it to a new directory, run the self-test, and check offline import and both backends. Test a real receiver with the camera-free demo and a compatible avatar before calling a release stable.

Update both project version fields and the changelog, then tag the verified commit with the app version prefixed by v. GitHub Actions tests the source and packages a Windows ZIP on pushes, pull requests and version tags. A separate runner checks the hash and starts the extracted application without a Python path. Publication is manual. Attach the exact tested ZIP files and their matching SHA256SUMS.txt to the GitHub release. Check the public downloads.

Do not commit avatars, weights, frames, personal diagnostics or build output. See [architecture](docs/architecture.md) and [privacy](docs/privacy.md).
