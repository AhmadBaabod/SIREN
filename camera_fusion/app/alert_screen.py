# SIREN · Live alert screen (Student 2). Run: streamlit run app/alert_screen.py
import os, sys, shutil, tempfile, subprocess, importlib.util
import numpy as np, pandas as pd, cv2, streamlit as st
PART = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # camera_fusion/
REPO = os.path.dirname(PART)
sys.path.append(PART)
from detector.camera import detect_boxes, draw_boxes, fuse, FusionV2, AlertSmoother, TrafficLight, make_alert_event, BEST_RULE


def load_siren_model():
    # Student 1's siren model, when merged. It may sit in its own top-level part folder (repo layout rule)
    # or inside this part; load it by file path, because the name `detector` already means camera_fusion/detector.
    for path in (os.path.join(REPO, "detector", "audio.py"), os.path.join(PART, "detector", "audio.py")):
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location("student1_siren_audio", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.score_audio, "Student 1 siren model (" + os.path.relpath(path, REPO).replace(os.sep, "/") + ")"
    from detector.audio_siren_esc50 import score_audio      # stand-in until Student 1's model is merged
    return score_audio, "Stand-in siren model (ESC-50 CNN)"


score_audio, SIREN_MODEL = load_siren_model()
SR, STEP, WIN = 22050, 3, 22050 * 3

st.set_page_config(page_title="SIREN · Live alert", layout="wide")
st.warning("⚠️ Simulated scenario: demo videos, not a live junction camera.")
rules = ["v2", "smart", "either", "both"]      # v2 = rule after Dr. Marir's review (3-s warm-up, longer siren if not seen)
rule = st.sidebar.selectbox("Fusion rule", rules, index=rules.index(BEST_RULE))
st.sidebar.caption(f"Siren model: {SIREN_MODEL}")
video = st.file_uploader("Junction video with sound", type=["mp4", "mov", "avi"])



def play(path):
    with open(path, "wb") as f:
        f.write(video.read())
    wav = path + ".wav"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        st.warning("ffmpeg is not installed, so the sound can't be read: the siren score stays 0 and only the camera counts. "
                   "Install ffmpeg (https://ffmpeg.org/download.html) and restart the app.")
    else:
        done = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), wav],
                              capture_output=True, text=True)
        if done.returncode != 0:
            st.warning("Couldn't read this video's sound (no audio track?), so the siren score stays 0. "
                       + (done.stderr.strip().splitlines() or [""])[-1])
    from scipy.io import wavfile
    audio = wavfile.read(wav)[1].astype(np.float32) / 32768 if os.path.exists(wav) else np.zeros(0, np.float32)
    left, right = st.columns([3, 1]); frame_box = left.empty()
    cam_bar, siren_bar, alert_box, light_box = right.empty(), right.empty(), right.empty(), right.empty()
    log_box = st.empty()
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    sm, tl, events, i, prev = AlertSmoother(), TrafficLight(), [], 0, False
    v2 = FusionV2()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % STEP == 0:
                t = i / fps; cam, boxes = detect_boxes(frame); end = int(t * SR)
                siren = score_audio(audio[max(0, end - WIN):end])
                raw = v2.update(t, cam, siren) if rule == "v2" else fuse(cam, siren, rule)
                alert = sm.update(raw); light = tl.update(alert, t)
                frame_box.image(draw_boxes(frame, boxes)[:, :, ::-1], channels="RGB")
                cam_bar.progress(min(cam, 1.0), text=f"Camera {cam:.2f}"); siren_bar.progress(min(siren, 1.0), text=f"Siren {siren:.2f}")
                alert_box.error(f"🚑 EMERGENCY VEHICLE ALERT at {t:.1f} s") if alert else alert_box.success("No emergency")
                light_box.markdown(f"### Traffic light: {'🟢' if light == 'green' else '🔴'} ({tl.state})")
                if alert and not prev:
                    events.append(make_alert_event(t, cam, siren, True, rule)); log_box.dataframe(pd.DataFrame(events))
                prev = alert
            i += 1
    finally:
        cap.release()          # release the file so the temp folder can be deleted (Windows)
    st.download_button("Download alert log (CSV)", pd.DataFrame(events).to_csv(index=False), "alerts.csv")


if video is not None and st.button("▶ Play"):
    with tempfile.TemporaryDirectory() as tmp:          # the uploaded copy and its .wav are deleted after playback
        play(os.path.join(tmp, os.path.basename(video.name)))
