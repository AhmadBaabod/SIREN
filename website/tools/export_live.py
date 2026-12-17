# export_live.py · regenerates website data. Run from anywhere: python website/tools/export_live.py
import os
REPO=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))
WEB=os.path.join(REPO,'website')
# Replays Student 2's exact alert-screen loop over the 4 demo clips and saves every step for the website.
import os, sys, json, subprocess, numpy as np, cv2
PART=REPO+'/camera_fusion'; sys.path.insert(0,PART)
from detector.camera import detect_boxes, fuse, AlertSmoother, TrafficLight
import importlib.util
# Student 1's final siren model (detector/audio.py re-exports score_audio from detector/audio_model.py)
_spec=importlib.util.spec_from_file_location('student1_siren_audio',os.path.join(REPO,'detector','audio.py'))
_mod=importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod); score_audio=_mod.score_audio
from scipy.io import wavfile
SR,STEP,WIN=22050,3,22050*3
out={}
for name in ['1_seen_and_heard','2_heard_hidden','3_normal_traffic','4_white_van']:
    path=f'{PART}/demo/{name}.mp4'; wav=f'/tmp/{name}.wav'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',path,'-ac','1','-ar',str(SR),wav],check=True)
    audio=wavfile.read(wav)[1].astype(np.float32)/32768
    cap=cv2.VideoCapture(path); fps=cap.get(cv2.CAP_PROP_FPS) or 25
    sm,tl,i,steps=AlertSmoother(),TrafficLight(),0,[]
    while True:
        ok,frame=cap.read()
        if not ok: break
        if i%STEP==0:
            t=i/fps; cam,boxes=detect_boxes(frame); end=int(t*SR)
            siren=score_audio(audio[max(0,end-WIN):end])
            raw=fuse(cam,siren,'smart'); alert=sm.update(raw); light=tl.update(alert,t)
            steps.append([round(t,3),round(cam,3),round(siren,3),int(raw),int(alert),light[0],tl.state[0],[[round(v,1) for v in b[:4]]+[round(b[4],3)] for b in boxes]])
        i+=1
    cap.release()
    out[name]={'fps':fps,'w':640,'h':480,'steps':steps}
    a=[s for s in steps if s[4]]; print(name,len(steps),'alert steps',len(a),'first',a[0][0] if a else None, 'max cam',max(s[1] for s in steps),'max siren',max(s[2] for s in steps))
    if not os.path.exists(WEB+f'/clips/{name}.mp4'): subprocess.run(['ffmpeg','-y','-loglevel','error','-i',path,'-c:v','libx264','-crf','23','-preset','veryfast','-pix_fmt','yuv420p','-c:a','aac','-b:a','96k','-movflags','+faststart',WEB+f'/clips/{name}.mp4'],check=True)
json.dump(out,open(WEB+'/live.json','w'),separators=(',',':'))
