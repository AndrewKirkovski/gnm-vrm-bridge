# Release notes

## 0.1.0-alpha.2

- Stop waits for the camera to close. Starting another action cannot restart an earlier capture.
- Calibrate waits for a new face detection before replacing the neutral pose.
- Cancel stops a benchmark after the current prediction. The app discards partial results.
- Diagnostics keeps the backend that produced the measurements. Starting a new action clears old measurements.
- The Windows ZIP includes the build guide linked from the README.

The GNM v4 model files are unchanged. You can reuse the models from alpha.1.

## 0.1.0-alpha.1

First Windows x64 preview. The portable app includes DirectML and CPU inference, a camera-free VMC test and two VRM face profiles. It supports offline model installation, neutral calibration and diagnostics.

The app tracks one face. Full body and hand tracking are outside this release. The CPU backend is slow. The Windows executable is unsigned. See [measurements and remaining checks](docs/benchmarks.md) before relying on the app for a broadcast.
