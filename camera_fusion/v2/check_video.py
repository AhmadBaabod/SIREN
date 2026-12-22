"""Check one video with the SIREN v2 system (camera v2 + siren v2 + rule v2), the same code as the one-time test.
Usage (from the repo root): python camera_fusion/v2/check_video.py my_video.mp4 [--out checked.mp4]
Writes a timeline plot (PNG), a CSV of every 0.2-s check, and an annotated copy of the video with sound."""
import os, sys, json, argparse, subprocess, tempfile
import numpy as np, cv2
from scipy.io import wavfile
HERE = os.path.dirname(os.path.abspath(__file__)); PART = os.path.dirname(HERE); REPO = os.path.dirname(PART)
sys.path.insert(0, PART); sys.path.insert(0, os.path.join(REPO, "detector"))
from detector.camera import detect_boxes, draw_boxes, FusionV2, AlertSmoother, CAMERA_ONNX  # noqa: E402
import audio_model                                                                            # noqa: E402
from audio_model import score_audio, SR, LEN                                                 # noqa: E402

STEP_S = 0.2


def read_audio(path):
    wav = os.path.join(tempfile.gettempdir(), "siren_check.wav")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), wav],
                       capture_output=True)
    if r.returncode != 0 or not os.path.exists(wav):
        return None
    a = wavfile.read(wav)[1].astype(np.float32)
    return a / 32768 if a.size else None


def check(path, out_video=None):
    audio = read_audio(path)
    has_sound = audio is not None and np.abs(audio).max() > 1e-4
    if not has_sound:
        print("WARNING: this video has no sound. Rule v2 never alerts on the camera alone, so it can only say 'no emergency'.")
        audio = np.zeros(1, np.float32)
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = None
    if out_video:
        tmp = os.path.join(tempfile.gettempdir(), "siren_check_noaudio.mp4")
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    fu, sm = FusionV2(step_s=STEP_S), AlertSmoother()
    rows, i, next_t, last = [], 0, 0.0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        if t + 1e-9 >= next_t:                                    # one check every 0.2 s of video
            cam, boxes = detect_boxes(frame); end = int(t * SR)
            siren = score_audio(audio[max(0, end - LEN):end]) if has_sound else 0.0
            raw = fu.update(t, cam, siren); alert = sm.update(raw)
            kind = "seen and heard" if (raw and siren >= 0.5 and cam >= 0.5) else ("heard only" if raw else "")
            last = dict(t=round(t, 2), camera=round(cam, 3), siren=round(siren, 3), raw=int(raw), alert=int(alert),
                        kind=kind, boxes=boxes)
            rows.append({k: v for k, v in last.items() if k != "boxes"}); next_t += STEP_S
        if out_video:
            img = draw_boxes(frame, last["boxes"]) if last else frame.copy()
            if last:
                bar = (0, 0, 200) if last["alert"] else (60, 60, 60)
                cv2.rectangle(img, (0, 0), (W, 44), bar, -1)
                txt = (f"{t:4.1f} s   camera {last['camera']:.2f}  siren {last['siren']:.2f}  "
                       + ("EMERGENCY ALERT" if last["alert"] else ("waiting for 3 s of sound" if t < 3 else "no alert")))
                cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7 if W >= 640 else 0.5, (255, 255, 255), 2,
                            cv2.LINE_AA)
            vw.write(img)
        i += 1
    cap.release()
    if out_video:
        vw.release()
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp]
        if has_sound:
            cmd += ["-i", path, "-map", "0:v", "-map", "1:a?", "-c:a", "aac"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-shortest", out_video]
        subprocess.run(cmd, check=True)
    al = [r for r in rows if r["alert"]]
    first = al[0] if al else None
    kinds = sorted({r["kind"] for r in rows if r["raw"] and r["kind"]})
    summary = dict(video=os.path.basename(path), seconds=round(i / fps, 1), checks=len(rows), has_sound=bool(has_sound),
                   verdict="EMERGENCY" if al else "NO EMERGENCY", first_alert_s=first["t"] if first else None,
                   alert_kinds=kinds, seconds_on_alert=round(len(al) * STEP_S, 1),
                   max_camera=max((r["camera"] for r in rows), default=0), max_siren=max((r["siren"] for r in rows), default=0),
                   models=dict(camera=CAMERA_ONNX, siren=audio_model.WEIGHTS, rule="v2 (3-s wait, 1-s heard-only, 2 of 3)"))
    return summary, rows


def plot(rows, summary, png):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = [r["t"] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(t, [r["camera"] for r in rows], label="camera v2", color="#2a78d6", lw=1.6)
    ax.plot(t, [r["siren"] for r in rows], label="siren v2", color="#e07b00", lw=1.6)
    for r in rows:
        if r["alert"]:
            ax.axvspan(r["t"] - STEP_S / 2, r["t"] + STEP_S / 2, color="#d62828", alpha=0.15, lw=0)
    ax.axhline(0.5, color="#888", ls=":", lw=1); ax.axhline(0.8, color="#888", ls="--", lw=1)
    ax.axvspan(0, min(3, max(t, default=3)), color="#999", alpha=0.12, lw=0)
    ax.set_ylim(0, 1.02); ax.set_xlabel("time in video (s)"); ax.set_ylabel("score")
    ax.set_title(f"{summary['video']}: {summary['verdict']}"
                 + (f", first alert at {summary['first_alert_s']} s" if summary["first_alert_s"] is not None else ""))
    ax.legend(loc="upper left", fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(png, dpi=120); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    base = os.path.splitext(a.video)[0]
    s, rows = check(a.video, a.out or base + "_checked.mp4")
    import csv
    with open(base + "_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    plot(rows, s, base + "_timeline.png")
    print(json.dumps(s, indent=1))
