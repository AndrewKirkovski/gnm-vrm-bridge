# Third-party notices

## Google GNM

The application uses Google GNM v4 under the [Apache License 2.0](LICENSE). Copyright 2026 Google LLC. See the [upstream repository](https://github.com/google/GNM) and the model cards for [GLR](https://huggingface.co/google/glr-v4), [GMR](https://huggingface.co/google/gmr-v4) and the [expression mapper](https://huggingface.co/google/gnm-expression-mapper-v4).

The offline archive contains unmodified model files with shorter names. The project supplies modified inference graphs generated from the GLR Small and GMR image signatures. The exporter maps operations to ONNX, expands the approximate GELU operation and selects the required outputs. Large tensors reference the original TFLite files. Channel names follow the original mapper metadata. The [manifest](https://github.com/AndrewKirkovski/gnm-vrm-bridge/blob/main/src/bridge/models.json) records exact sources and digests.

## Windows bundle

The package includes CPython and Tcl/Tk, OpenCV, NumPy, LiteRT, ONNX Runtime with DirectML, python-osc and dependencies. See the licenses directory in the Windows ZIP for their terms and component notices. PyInstaller packages the app under its bootloader exception. The original source for the [OpenCV wheels and their FFmpeg build](https://github.com/opencv/opencv-python) is available upstream.

VSeeFace, OBS Studio and avatar files are separate downloads. Each has its own license.
