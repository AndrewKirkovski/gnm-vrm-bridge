# Local data and privacy

The bridge processes frames in memory. It does not record images, access the microphone, send telemetry or upload your avatar. Camera access starts with Start tracking or the explicit live test. The app sends expression weights and head rotation to a local UDP port. Other local software listening on that port can read the motion.

Download models requests the three pinned public files from Hugging Face and its download hosts. Those services receive normal network request information. Import ZIP works offline. Tracking uses local files after setup.

The application stores models under `%LOCALAPPDATA%\GNM-VRM-Bridge\models`. Settings can contain a custom profile path. Diagnostic exports include app version, backend, model presence and recent counters or benchmark timings. They exclude frames and profile paths.

To uninstall, close the app and remove its extracted folder. Remove the local data folder separately if you no longer need cached models or settings. VSeeFace, OBS and your call app handle their own settings and data.
