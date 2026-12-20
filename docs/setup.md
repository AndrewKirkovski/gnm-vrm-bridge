# Windows setup and troubleshooting

Use 64-bit Windows 11 with a webcam and a recent graphics driver. DirectML uses the default Windows graphics adapter. CPU mode is available for diagnostics. Allow space for the application, 1.91 GB of model files and the optional 1.78 GB offline archive. The reference PC has an RTX 4080. Minimum graphics memory has not been measured.

Download the application ZIP from [Releases](https://github.com/AndrewKirkovski/gnm-vrm-bridge/releases). To check the download, run `Get-FileHash -LiteralPath .\GNM-VRM-Bridge-win-x64.zip` in PowerShell in your download folder. Compare the hash with the matching line in `SHA256SUMS.txt`. Extract all files to a writable folder. Keep the executable and its `_internal` folder together. The executable is unsigned.

## Connect VSeeFace

1. Download [VSeeFace](https://www.vseeface.icu/) and extract it separately. Open your VRM 0.x avatar. Choose **[OpenSeeFace tracking]** in the camera list to leave the physical camera available to the bridge.
2. Open **Settings** and **General settings** in VSeeFace. Enable **VMC receiver (disables tracking)** and set its receiving port to `39539`. Turn off the receiver's **Track** overrides, including **Track face features**. Leave **Send data with VMC protocol** off.
3. Launch the bridge and match the VMC port. Select **Test motion (10 s)**. The test sends a repeating head turn, blinks and mouth movement. It ends at neutral. It uses no camera and no Google weights.
4. Choose **Download models**, or select **Import ZIP** and open the model ZIP without extracting it. Both methods check each SHA-256 digest. If interrupted, try again. Verified files are reused. The current incomplete file starts over.
5. Start with camera index 0. Face forward with a relaxed mouth when you click **Start tracking**. Tracking starts after file checks and model loading. Select **Calibrate** to recenter. Hold a neutral expression until the tracker finds your face again. Check blinks, smiles and jaw movement. Move out of frame and check that motion returns toward neutral.

```mermaid
flowchart LR
  A[Webcam] --> B[GNM VRM Bridge]
  B -->|Local VMC port 39539| C[VSeeFace with your VRM]
  C -->|Game Capture| D[OBS Studio]
  D -->|Virtual camera| E[Call app]
```

## Use the avatar in a call

In [OBS Studio](https://obsproject.com/), create a scene. Add **Game Capture** and choose **Capture specific window**. Select VSeeFace and enable **Allow transparency**. Hide the VSeeFace controls and put an image or color source below the avatar in OBS. Leave the physical webcam out of the scene.

Check the preview before selecting **Start Virtual Camera**. In the call app, choose **OBS Virtual Camera**. Transparency applies to the OBS layer. Other participants see the composed scene. Use an installed OBS copy with the virtual camera component. See the [OBS guide](https://obsproject.com/kb/virtual-camera-guide).

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Avatar stays still in the test | Match the receive port and turn off local tracking overrides. Local UDP has no acknowledgement. |
| Head turns but mouth stays closed | Switch between Basic and ARKit. Check the VRM clip names and capitalization. |
| Camera cannot open | Close other camera users. Try index 1 or 2. Check Windows camera access for desktop apps. |
| Searching for face | Center one well-lit face. Move closer. Check the lens cover and camera index. |
| Camera disconnects | Reconnect the device and click Start tracking again. |
| Waiting for camera release | Wait for the driver to finish the current read or close the app. Start tracking becomes available after the camera closes. |
| DirectML fails | Update the display driver or use CPU mode to isolate a GPU problem. |
| Motion lags | Close GPU-heavy tasks. Reduce smoothing. Compare processing time to the benchmark. |
| Models fail verification | Retry Download models or use the official offline pack. Check free disk space. |

To compare DirectML and CPU, run **Benchmark** for each backend. **Cancel** stops the benchmark after the current prediction finishes. Save **Diagnostics** before starting another action, which clears the measurements. Changing the backend selection alone keeps the original result and its backend.

For a support request, review the exported JSON before sharing. Include the app version and the failing step. Keep personal files out of public issues.
