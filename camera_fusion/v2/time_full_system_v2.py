# Time one full check with the v2 models and rule v2 on this machine's CPU.
# Run from the repo root: python camera_fusion/v2/time_full_system_v2.py
# One check = camera v2 on one frame + siren v2 on the last 3 s + FusionV2. 300 checks from the 40 test clips
# (every 10th check), three passes. Video decoding and audio extraction are not timed.
import os, sys, json, time, subprocess, tempfile, platform, importlib.util
import numpy as np, cv2
from scipy.io import wavfile
HERE = os.path.dirname(os.path.abspath(__file__)); PART = os.path.dirname(HERE); REPO = os.path.dirname(PART)
sys.path.insert(0, PART)
from detector.camera import detect_frame, FusionV2, CAMERA_ONNX
spec = importlib.util.spec_from_file_location("s1", os.path.join(REPO, "detector", "audio.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
SR, WIN = 22050, 66150
clips = sorted(f for f in os.listdir(os.path.join(HERE, "clips", "test")) if f.endswith(".mp4"))
frames, auds, ts = [], [], []
for name in clips:
    path = os.path.join(HERE, "clips", "test", name); wav = os.path.join(tempfile.gettempdir(), name + ".wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), wav], check=True)
    a = wavfile.read(wav)[1].astype(np.float32) / 32768
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 15; i = 0; k = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % 3 == 0:
            if k % 10 == 0:
                e = int(i / fps * SR); frames.append(f); auds.append(a[max(0, e - WIN):e]); ts.append(i / fps)
            k += 1
        i += 1
    cap.release()
frames, auds, ts = frames[:300], auds[:300], ts[:300]
for f, a in zip(frames[:10], auds[:10]): detect_frame(f); m.score_audio(a)          # warm-up
runs = []
for rep in range(3):
    cam, sir, tot = [], [], []; fu = FusionV2()
    for f, a, t in zip(frames, auds, ts):
        t0 = time.perf_counter(); c = detect_frame(f); t1 = time.perf_counter(); s = m.score_audio(a); t2 = time.perf_counter()
        fu.update(max(t, 3.0), c, s); t3 = time.perf_counter()
        cam.append(t1 - t0); sir.append(t2 - t1); tot.append(t3 - t0)
    ms = lambda v: dict(median=round(1000 * np.median(v), 1), p95=round(1000 * np.percentile(v, 95), 1))
    runs.append(dict(camera_ms=ms(cam), siren_ms=ms(sir), full_check_ms=ms(tot), full_checks_per_s=round(1 / np.median(tot), 1)))
R = dict(models=dict(camera=CAMERA_ONNX, siren=sys.modules["audio_model"].WEIGHTS), checks_per_run=len(frames),
         runs=runs, cpu_cores=os.cpu_count(), cpu=platform.processor() or platform.machine(),
         full_check_median_ms_range=[min(r["full_check_ms"]["median"] for r in runs), max(r["full_check_ms"]["median"] for r in runs)])
print(json.dumps(R, indent=1))
json.dump(R, open(os.path.join(HERE, "results", "system_timing_v2.json"), "w"), indent=1)
