# Run: python camera_fusion/tools/fusion_final_siren.py
# Recompute the fusion results with Student 1's final siren model, with clear definitions,
# and time the full system (camera + siren + fusion) per check on this CPU.
import sys, os, time, json, subprocess, importlib.util, numpy as np, pandas as pd, cv2
from scipy.io import wavfile
HERE=os.path.dirname(os.path.abspath(__file__)); PART=os.path.dirname(HERE); REPO=os.path.dirname(PART); sys.path.insert(0,PART)
import tempfile; TMP=tempfile.gettempdir()
from detector.camera import detect_frame, fuse, AlertSmoother
spec=importlib.util.spec_from_file_location('s1',f'{REPO}/detector/audio.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
SR,WIN,STEP=22050,66150,3
CASES={'1_seen_and_heard':True,'2_heard_hidden':True,'3_normal_traffic':False,'4_white_van':False}
sig={}; times={'camera':[],'siren':[],'fusion':[],'total':[]}
for k in CASES:
    p=f'{PART}/demo/{k}.mp4'; w=os.path.join(TMP,f'{k}.wav')
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',p,'-ac','1','-ar',str(SR),w],check=True)
    a=wavfile.read(w)[1].astype(np.float32)/32768
    cap=cv2.VideoCapture(p); fps=cap.get(5); i=0; rows=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        if i%STEP==0:
            t=i/fps; e=int(t*SR)
            t0=time.perf_counter(); c=detect_frame(f); t1=time.perf_counter()
            s=float(m.score_audio(a[max(0,e-WIN):e])); t2=time.perf_counter()
            _=fuse(c,s,'smart'); t3=time.perf_counter()
            times['camera'].append(t1-t0); times['siren'].append(t2-t1); times['fusion'].append(t3-t2); times['total'].append(t3-t0)
            rows.append(dict(t=t,camera=c,siren=s))
        i+=1
    sig[k]=pd.DataFrame(rows); sig[k].attrs['dur']=i/fps
rows=[]
for rule in ['either','both','smart']:
    for k,amb in CASES.items():
        s=sig[k]; sm=AlertSmoother(); al=np.array([sm.update(fuse(c,x,rule)) for c,x in zip(s.camera,s.siren)])
        ons=int(np.sum(al[1:]&~al[:-1])+al[0]); first=float(s.t[al].iloc[0]) if al.any() else None
        rows.append(dict(rule=rule,case=k,ambulance=amb,duration_s=round(s.attrs['dur'],2),alert_switch_ons=ons,first_alert_s=first,
                         alert_on_share=round(float(al.mean()),3)))
df=pd.DataFrame(rows); print(df.to_string())
summ=[]
for rule,g in df.groupby('rule',sort=False):
    a=g[g.ambulance]; n=g[~g.ambulance]
    fa=int(n.alert_switch_ons.sum()); mins=n.duration_s.sum()/60
    summ.append(dict(rule=rule, ambulance_clips_caught=f"{int((a.alert_switch_ons>0).sum())}/{len(a)}",
                     recall=float((a.alert_switch_ons>0).mean()),
                     false_alarms=fa, no_ambulance_minutes=round(mins,3), false_alarms_per_min=round(fa/mins,2),
                     mean_time_to_alert_s=None if a.first_alert_s.isna().all() else round(a.first_alert_s.mean(),2)))
S=pd.DataFrame(summ); print(S.to_string())
T={k+'_mean_ms':round(1000*np.mean(v),1) for k,v in times.items()}; T['p95_total_ms']=round(1000*np.percentile(times['total'],95),1)
T['checks_per_s_full_system']=round(1/np.mean(times['total']),1); T['cpu_cores']=os.cpu_count(); T['checks']=len(times['total'])
import onnxruntime, torch; T['onnxruntime']=onnxruntime.__version__; T['torch']=torch.__version__; T['torch_threads']=torch.get_num_threads()
print(json.dumps(T,indent=1))
out=os.path.join(PART,'results','final_siren')+os.sep; os.makedirs(out,exist_ok=True)
df.to_csv(out+'fusion_per_clip_final_siren.csv',index=False); S.to_csv(out+'fusion_rules_final_siren.csv',index=False); # timing: see tools/time_full_system.py (with warm-up)
for k,s in sig.items(): s.to_csv(out+f'signals_{k}.csv',index=False)
