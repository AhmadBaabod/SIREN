# Run on Colab: python detector/tools/eval_urbansound8k.py  (streams UrbanSound8K from Hugging Face, ~10 min on CPU)
import os, sys, io, subprocess, importlib.util, numpy as np, pandas as pd, json, time, soundfile as sf, librosa
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
subprocess.run([sys.executable,'-m','pip','-q','install','-U','datasets'],check=False)
from datasets import load_dataset, Audio
os.chdir('/content')
if not os.path.exists('/content/SIREN'): subprocess.run(['git','clone','-q','--depth','1','https://github.com/AhmadBaabod/SIREN','/content/SIREN'],check=True)
spec=importlib.util.spec_from_file_location('s1','/content/SIREN/detector/audio.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ds=load_dataset('danavery/urbansound8K',split='train',streaming=True).cast_column('audio',Audio(decode=False))
SR,LEN=22050,66150; rows=[]; t=time.time()
for i,ex in enumerate(ds):
    y,sr=sf.read(io.BytesIO(ex['audio']['bytes']),dtype='float32',always_2d=True); y=y.mean(axis=1)
    if sr!=SR: y=librosa.resample(y,orig_sr=sr,target_sr=SR,res_type='soxr_hq')
    if len(y)>LEN: s0=(len(y)-LEN)//2; y=y[s0:s0+LEN]
    rows.append(dict(file=ex.get('slice_file_name'),fold=ex.get('fold'),cls=ex.get('class') or ex.get('label'),score=float(m.score_audio(y))))
    if i%1000==0: print(i,'clips',round((time.time()-t)/60,1),'min',flush=True)
meta=pd.DataFrame(rows); print('total',len(meta),'clips in',round((time.time()-t)/60,1),'min')
meta.to_csv('/content/us8k_scores_final_siren.csv',index=False)
meta['is_siren']=meta.cls=='siren'; meta['pred']=meta.score>=0.5
def rep(d): return dict(n=len(d),sirens=int(d.is_siren.sum()),accuracy=round(accuracy_score(d.is_siren,d.pred),3),precision=round(precision_score(d.is_siren,d.pred,zero_division=0),3),
                       recall=round(recall_score(d.is_siren,d.pred),3),F1=round(f1_score(d.is_siren,d.pred,zero_division=0),3))
R={'all_clips':rep(meta)}
sir=meta[meta.is_siren]; oth=meta[~meta.is_siren]
bal=[rep(pd.concat([sir,oth.sample(len(sir),random_state=s)])) for s in range(20)]
R['balanced_mean_of_20']={k:round(float(np.mean([b[k] for b in bal])),3) for k in ['accuracy','precision','recall','F1']}
R['roc_auc_all']=round(roc_auc_score(meta.is_siren,meta.score),3)
tn,fp,fn,tp=confusion_matrix(meta.is_siren,meta.pred).ravel(); R['confusion']=dict(tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
R['flagged_as_siren_per_class']={c:round(float(g.pred.mean()),3) for c,g in meta.groupby('cls')}
R['n_per_class']={c:int(len(g)) for c,g in meta.groupby('cls')}
print('RESULTS_JSON '+json.dumps(R))
