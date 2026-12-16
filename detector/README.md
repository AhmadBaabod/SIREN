# Part 1 · Siren detector (Student 1, Omar Abdulkarim)

A small CNN that hears a siren. Input: 3 s of mono audio at 22,050 Hz. It turns the window into a
128-band log-mel spectrogram, normalises it with `models/norm.json`, and returns the siren confidence (0–1).

| File | What it is |
|---|---|
| `audio_model.py` | `SirenCNN` (4 conv blocks 16→32→64→128, global average pool, 1 output) and `score_audio(window)` |
| `audio.py` | the name the alert screen looks for; it re-exports `score_audio` from `audio_model.py` |
| `models/siren_cnn.pt` | trained weights (state dict) |
| `models/norm.json` | spectrogram mean / std used in training |

```python
from detector.audio_model import score_audio
p = score_audio(window)   # window: 1-D numpy array, mono, 22,050 Hz, about 3 s
```

Data: Large-scale Emergency Siren & Road Noise dataset (see the project plan).

## Check on the part 2 demo clips

Run with part 2's camera model and the fusion rules (camera_fusion), 3 s windows every 0.2 s:

| Clip | Mean siren score |
|---|---|
| 1 seen and heard | 0.72 |
| 2 heard, ambulance hidden | 0.68 |
| 3 normal traffic | 0.19 |
| 4 white van (look-alike) | 0.19 |

The alert screen (`camera_fusion/app/alert_screen.py`) now picks this model up automatically
instead of the ESC-50 stand-in.

With this model the fusion check on the 4 clips gives: `smart` rule 0 missed, 1 false alarm (white van clip),
2.2 s mean time to alert; `either` 0 missed, 2 false alarms; `both` misses both ambulance clips.
(With the ESC-50 stand-in, `smart` had 0 false alarms, so the van clip is worth a look.)
Omar's own test accuracy / precision / recall still need to go into the main README results table.
