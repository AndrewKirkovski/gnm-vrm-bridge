# How tracking works

The main window runs on the Tk event loop. A worker loads verified weights and runs inference. A capture thread keeps a queue of one frame. It replaces stale frames so a slow prediction cannot create a video backlog.

1. OpenCV reads BGR frames. GLR Small locates a face on a 448-pixel RGB crop. The tracker checks uncertainty, refines the initial box and refreshes it every third frame. Search alternates between the full image and smaller windows after loss.
2. GMR receives a 252-pixel RGB crop. The bridge uses the 383 expression coefficients and four rotation matrices. The GPU path loads generated ONNX graphs against the original TFLite weights. The CPU path uses LiteRT directly. Both skip iterative fitting.
3. Google's LiteRT mapper produces 68 OpenXR values. The bridge composes neck and head rotation, subtracts the neutral pose and converts to a Unity quaternion. Eye rotations supply gaze. Profile mapping adjusts expression weights against the neutral frame.
4. The sender writes one OSC bundle per tracking update to localhost. Each bundle contains `/VMC/Ext/OK`, `/VMC/Ext/T`, a Head `/VMC/Ext/Bone/Pos`, named `/VMC/Ext/Blend/Val` messages and `/VMC/Ext/Blend/Apply`. See the [VMC specification](https://protocol.vmc.info/english.html). Only the head and face are driven. The receiver controls the remaining pose.

The first accepted frame sets neutral. Calibrate forces a fresh GLR check on each frame until a face is detected. The previous neutral pose stays in effect until then. Motion decays toward neutral when the face is missing.

Each run has its own stop signal. On stop or disconnect the bridge sends a final neutral packet and closes the socket. UDP cannot confirm receipt. The window waits for the capture thread to release the camera before enabling another run. If a driver stalls for more than two seconds during shutdown, you can close the window. The command-line live test reports a timeout in this case.
