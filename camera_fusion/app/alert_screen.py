# SIREN · Live alert screen (Student 2). Run: streamlit run app/alert_screen.py
import os, sys, tempfile, subprocess
import numpy as np, pandas as pd, cv2, streamlit as st
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detector.camera import detect_frame, fuse, AlertSmoother, TrafficLight, make_alert_event, BEST_RULE
try:
    from detector.audio import score_audio                 # Student 1's model, when merged
except ImportError:
    from detector.audio_siren_esc50 import score_audio     # Student 2's stand-in
SR, STEP, WIN = 22050, 3, 22050 * 3

st.set_page_config(page_title="SIREN · Live alert", layout="wide")
st.warning("⚠️ Simulated scenario: demo videos, not a live junction camera.")
rules = ["either", "both", "smart"]
rule = st.sidebar.selectbox("Fusion rule", rules, index=rules.index(BEST_RULE))
video = st.file_uploader("Junction video with sound", type=["mp4", "mov", "avi"])

@st.cache_resource
def load_drawer():
    from ultralytics import YOLO
    return YOLO(os.path.join(os.path.dirname(__file__), "..", "models", "emergency_yolov8n.onnx"), task="detect")

if video is not None and st.button("▶ Play"):
    path = os.path.join(tempfile.mkdtemp(), video.name); open(path, "wb").write(video.read())
    wav = path + ".wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), wav])
    from scipy.io import wavfile
    audio = wavfile.read(wav)[1].astype(np.float32) / 32768 if os.path.exists(wav) else np.zeros(0, np.float32)
    left, right = st.columns([3, 1]); frame_box = left.empty()
    cam_bar, siren_bar, alert_box, light_box = right.empty(), right.empty(), right.empty(), right.empty()
    log_box = st.empty()
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    sm, tl, events, i, prev, drawer = AlertSmoother(), TrafficLight(), [], 0, False, load_drawer()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % STEP == 0:
            t = i / fps; cam = detect_frame(frame); end = int(t * SR)
            siren = score_audio(audio[max(0, end - WIN):end])
            alert = sm.update(fuse(cam, siren, rule)); light = tl.update(alert, t)
            frame_box.image(drawer.predict(frame, imgsz=416, conf=0.25, verbose=False)[0].plot()[:, :, ::-1], channels="RGB")
            cam_bar.progress(min(cam, 1.0), text=f"Camera {cam:.2f}"); siren_bar.progress(min(siren, 1.0), text=f"Siren {siren:.2f}")
            alert_box.error(f"🚑 EMERGENCY VEHICLE ALERT at {t:.1f} s") if alert else alert_box.success("No emergency")
            light_box.markdown(f"### Traffic light: {'🟢' if light == 'green' else '🔴'} ({tl.state})")
            if alert and not prev:
                events.append(make_alert_event(t, cam, siren, True, rule)); log_box.dataframe(pd.DataFrame(events))
            prev = alert
        i += 1
    cap.release()
    st.download_button("Download alert log (CSV)", pd.DataFrame(events).to_csv(index=False), "alerts.csv")
