# SIREN website (Student 4)

A static website for the whole SIREN project: a live intersection console, a route planner,
a traffic forecast explorer, results, team and the demo video. No server is needed.

- **Live site (GitHub Pages):** https://ahmadbaabod.github.io/SIREN/website/
- **Demo video page (GitHub Pages):** https://ahmadbaabod.github.io/SIREN/website/video.html
- **Video file:** [siren_demo.mp4](siren_demo.mp4)

## Pages

| Page | What it shows | Where the numbers come from |
|---|---|---|
| Live console | Demo clip with YOLOv8n boxes, siren score, fused alert, simulated traffic light, event log; route planned when the alert fires; upload your own video to run both models in the browser | Student 2's `camera_fusion` code, replayed every 3rd frame (`tools/export_live.py`); in-browser models are the same ONNX/CNN weights (`tools/export_siren.py`) |
| Check a video | Upload any video with sound; both models scan it every 0.2 s and the page says **Emergency detected** or **No emergency**, with the first alert time, highest siren and camera scores, a score timeline and boxes on playback. Runs in the browser; the video never leaves the device | Camera: Part 2's YOLOv8n ONNX. Siren score = geometric mean of Part 1's CNN (Omar, exported by `tools/export_omar_siren.py`) and the ESC-50 model, so both must agree; Omar's model alone scores music and speech as sirens (≈1.0). On the 4 demo clips: both ambulance clips alert, normal traffic and the white van do not; music and speech test videos do not |
| Route planner | Map of the 207 METR-LA sensors coloured by predicted speed; SIREN route vs baseline route | MTGNN forecasts for 48 recorded test hours (`tools/export_forecasts.py`); routing logic checked against `smart_route_advisor` on 24 trips (all identical) |
| Forecast | Per-sensor MTGNN forecast vs recorded speeds, average error per hour | same saved forecasts |
| Results / Team / Demo | Results of all four parts, team, narrated demo video | project results files |

Arabic / English: the button in the top bar.

Simulated scenario: the demo clips are still pictures with mixed sound, and the traffic data is
recorded Los Angeles freeway data (2012). It is not a live traffic service, GPS navigation or a real traffic light.

## Run locally

```
cd website
python -m http.server 8000
# open http://localhost:8000
```

(Opening index.html directly from disk does not work, because the page loads its data files.)

## Turn on GitHub Pages (repo admin, once)

Settings → Pages → Build and deployment → Source: *Deploy from a branch* → Branch: `main`, folder `/ (root)` → Save.
After about a minute the site is at https://ahmadbaabod.github.io/SIREN/website/
