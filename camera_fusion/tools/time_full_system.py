# Run: python camera_fusion/tools/time_full_system.py  (after fusion_final_siren.py, which writes the .wav files)
import sys, time, json, os, subprocess, importlib.util, numpy as np, cv2
from scipy.io import wavfile
HERE=os.path.dirname(os.path.abspath(__file__)); PART=os.path.dirname(HERE); REPO=os.path.dirname(PART); sys.path.insert(0,PART)
import tempfile; TMP=tempfile.gettempdir()
from detector.camera import detect_frame, fuse
spec=importlib.util.spec_from_file_location('s1',f'{REPO}/detector/audio.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
SR,WIN=22050,66150
frames=[]; auds=[]
for k in ['1_seen_and_heard','2_heard_hidden','3_normal_traffic','4_white_van']:
    a=wavfile.read(os.path.join(TMP,f'{k}.wav'))[1].astype(np.float32)/32768
    cap=cv2.VideoCapture(f'{REPO}/camera_fusion/demo/{k}.mp4'); i=0
    while True:
        ok,f=cap.read()
        if not ok: break
        if i%3==0: e=int(i/15*SR); frames.append(f); auds.append(a[max(0,e-WIN):e])
        i+=1
for f,a in zip(frames[:10],auds[:10]): detect_frame(f); m.score_audio(a)   # warm-up
runs=[]
for rep in range(3):                       # three full passes over all 300 checks; machine load varies between passes
    cam=[];sir=[];tot=[]
    for f,a in zip(frames,auds):
        t0=time.perf_counter(); c=detect_frame(f); t1=time.perf_counter(); s=m.score_audio(a); t2=time.perf_counter(); fuse(c,s,'smart'); t3=time.perf_counter()
        cam.append(t1-t0); sir.append(t2-t1); tot.append(t3-t0)
    ms=lambda v: dict(median=round(1000*np.median(v),1), mean=round(1000*np.mean(v),1), p95=round(1000*np.percentile(v,95),1))
    runs.append(dict(camera_ms=ms(cam), siren_ms=ms(sir), full_check_ms=ms(tot), camera_only_fps=round(1/np.median(cam),1), full_checks_per_s=round(1/np.median(tot),1)))
R=dict(checks_per_run=len(frames), runs=runs, cpu_cores=os.cpu_count(),
       full_check_median_ms_range=[min(r['full_check_ms']['median'] for r in runs), max(r['full_check_ms']['median'] for r in runs)],
       note='one check = camera on 1 frame + siren on last 3 s + smart fusion; the system needs 5 checks/s (every 3rd frame of 15 fps video); video decoding and audio extraction not included')
print(json.dumps(R,indent=1)); import platform; R['cpu']=platform.processor() or platform.machine()
json.dump(R,open(os.path.join(PART,'results','final_siren','system_timing.json'),'w'),indent=1)
