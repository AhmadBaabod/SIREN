# Siren v1 vs v2 on the 4 original demo clips (camera_fusion/demo/), full 3-s windows every 0.2 s. Run from the repo root.
# Result: camera_fusion/v2/results/demo_clips_siren_v1_v2.json
import os, sys, subprocess, numpy as np, json
from scipy.io import wavfile
sys.path.insert(0,'/home/claude/siren')
import importlib
res={}
for w in ['siren_cnn.pt','siren_cnn_v2.pt']:
    os.environ['SIREN_AUDIO_WEIGHTS']=w
    import detector.audio_model as am; importlib.reload(am)
    for name in ['1_seen_and_heard','2_heard_hidden','3_normal_traffic','4_white_van']:
        p=f'camera_fusion/demo/{name}.mp4'; subprocess.run(['ffmpeg','-y','-loglevel','error','-i',p,'-ac','1','-ar','22050','/tmp/d.wav'],check=True)
        a=wavfile.read('/tmp/d.wav')[1].astype(np.float32)/32768
        sc=[am.score_audio(a[e-66150:e]) for e in range(66150,len(a)+1,4410)]   # full windows only, every 0.2 s
        res.setdefault(name,{})[w]=dict(max=round(max(sc),3),median=round(float(np.median(sc)),3),share_ge_0_5=round(float(np.mean(np.array(sc)>=0.5)),3))
print(json.dumps(res,indent=1))
json.dump(res,open('camera_fusion/v2/results/demo_clips_siren_v1_v2.json','w'),indent=1)
