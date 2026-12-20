# Performance and verification

The reference PC ran Windows 11 x64 on a Core i7-13700KF and RTX 4080. The measurements apply to the development build of 0.1.0-alpha.1.

| Test | Result |
| --- | --- |
| LiteRT CPU, GMR only, eight threads | 476 to 520 ms per prediction |
| DirectML GMR and LiteRT mapper, 30 warm iterations | 43.82 FPS, 22.83 ms median |
| GLR, GMR and mapper on a repeated portrait, 60 warm iterations | 41.56 FPS, 26.8 ms p95 |
| Webcam capture and face search | About 30 FPS, no detected face |

The portrait run used the [Google sample image](https://github.com/google/GNM/blob/main/gnm/prediction/fitter/sample_data/single_image/image_01.jpg) with the detector refreshed every third frame. A blank image cleared tracking. An earlier GPU graph matched the reference GMR output within 0.00001 on a blank image, a resized portrait and seeded noise. These checks cover model execution. They do not measure camera-to-display latency.

The two short webcam checks returned no accepted face in 213 and 181 frames. The cause was not established. Live facial accuracy, a complete rendered avatar test and OBS call output remain unverified. Treat 30 tracking updates per second and less than 150 ms motion latency as targets.

Use Benchmark for a synthetic, camera-free test. It excludes detection, capture and rendering. Processing in the live window measures the interval from frame delivery to local UDP send. Check the face status and tracked-frame count in Diagnostics before comparing rates.
