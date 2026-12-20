# GNM VRM Bridge

Animate a VRM avatar from a webcam on Windows. The bridge runs [Google GNM Prediction](https://google.github.io/GNM/prediction/index.html) locally and sends head rotation and facial expressions to VSeeFace. You can put the avatar over a background in OBS and use it in a video call.

[Download the Windows preview](https://github.com/AndrewKirkovski/gnm-vrm-bridge/releases) · [Setup and troubleshooting](docs/setup.md) · [Measurements](docs/benchmarks.md) · [Build guide](CONTRIBUTING.md)

**Alpha preview.** The app includes a motion test that works without a camera or model download. Live tracking quality and receiver compatibility still need validation. Bring your own VRM 0.x avatar. No avatar, camera driver or third-party viewer is included.

<img src="docs/tracker.jpg" width="420" alt="GNM VRM Bridge with model setup, camera and VMC settings, and tracking controls">

## Quick start

1. Download `GNM-VRM-Bridge-win-x64.zip` from Releases. Extract the entire folder and open `GNM-VRM-Bridge.exe`. No Python installation is needed.
2. Open a VRM 0.x avatar in [VSeeFace](https://www.vseeface.icu/). Select **[OpenSeeFace tracking]** in the camera list. Enable **VMC receiver (disables tracking)** on port `39539`, with local tracking overrides off.
3. Choose **ARKit** for an avatar with 52 face clips or **Basic** for standard VRM presets. Click **Test motion (10 s)**. Look for a head turn and jaw movement. Check the [receiver setup](docs/setup.md) if the avatar stays still.
4. Click **Download models** once, or **Import ZIP** with the separate `GNM-Models-v4.zip`. Wait for verification. The files take about 1.91 GB after installation.
5. Look at the camera with your face relaxed and click **Start tracking**. Click **Calibrate** to set a new neutral pose. Click **Stop** before changing settings.

For video calls, [capture the avatar in OBS](docs/setup.md#use-the-avatar-in-a-call). The bridge sends motion data only. It never outputs a raw camera feed.

## Project

- [Settings and custom avatar profiles](docs/profiles.md)
- [How prediction and VMC work](docs/architecture.md)
- [Data and privacy](docs/privacy.md)
- [Release notes](CHANGELOG.md) and [third-party notices](THIRD_PARTY_NOTICES.md)

This independent project uses the [Apache License 2.0](LICENSE). Google, VSeeFace and OBS do not sponsor it.
