# Configuration and avatar profiles

VSeeFace accepts VRM 0.x. Check the avatar's exported expression clips. A mesh shape alone does not make an addressable VRM clip.

| Control | Default | Effect |
| --- | --- | --- |
| Camera index | 0 | Windows camera number, 0 to 32 |
| VMC port | 39539 | Local UDP receiver port, 1 to 65535 |
| Inference | DirectML | GPU graphs or CPU LiteRT |
| Head sensitivity | 1 | Rotation multiplier, 0 to 2 |
| Expression gain | 1.4 | Face multiplier, 0 to 3 |
| Smoothing | 0.35 | Previous frame weight, 0 to 0.95 |
| Custom ear clips | Off | Sends Ears Up and Ears Back from brow movement |

ARKit sends 52 named controls, including eight gaze values derived from eye rotations. Basic sends Blink_L, Blink_R, A, U, O and Joy. Mouth movement follows the face. The app does not analyze audio or infer phonemes. Ear motion works only if your model has matching clips. It is an approximation based on eyebrows.

## Custom clips

Copy an example from the ZIP's profiles folder. Open **Load custom profile** and select your UTF-8 JSON file. Stop tracking before editing the profile. For example, an avatar with these exact clip names could use the following mapping.

```json
{
  "JawOpen": ["jaw_drop"],
  "Blink_L": ["eyes_closed_l"],
  "Blink_R": ["eyes_closed_r"],
  "Smile": ["lip_corner_puller_l", "lip_corner_puller_r"],
  "TongueOut": ["tongue_out"]
}
```

Each key is a case-sensitive destination name. Each list contains one or more [OpenXR channel names](https://github.com/AndrewKirkovski/gnm-vrm-bridge/blob/main/src/bridge/channels.json). The strongest neutral-adjusted value wins. Use 1 to 128 clips. Google's eight eyes_look channels stay zero. Only the built-in ARKit profile adds derived gaze.

The application saves settings when you start an operation. To reset them, close the app and rename `%LOCALAPPDATA%\GNM-VRM-Bridge\settings.json`. To upgrade, extract the new application to a separate folder. Verified models and settings remain available.
