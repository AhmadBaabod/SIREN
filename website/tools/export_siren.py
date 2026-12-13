# export_siren.py · regenerates website data. Run from anywhere: python website/tools/export_siren.py
import os
REPO=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))
WEB=os.path.join(REPO,'website')
import sys, json, torch, numpy as np
sys.path.insert(0,REPO+'/camera_fusion')
from detector.audio_siren_esc50 import siren_model, MEL_FB, logmel
class Head(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,lm):  # lm: (1,1,64,130) log-mel
        x=(lm-s.m.mu)/s.m.sd
        return torch.sigmoid(s.m.head(s.m.features(x).mean(dim=(2,3))).squeeze(1))
h=Head(siren_model).eval()
torch.onnx.export(h,torch.zeros(1,1,64,130),WEB+'/ort/siren_cnn.onnx',input_names=['lm'],output_names=['p'],opset_version=13,dynamo=False)
fb=MEL_FB.numpy()
rows=[]
for r in fb:
    nz=np.nonzero(r)[0]; a,b=int(nz[0]),int(nz[-1])+1
    rows.append([a,[float(f'{v:.7g}') for v in r[a:b]]])
json.dump(rows,open(WEB+'/ort/mel.json','w'),separators=(',',':'))
# check: equivalence on a random wave
w=np.random.RandomState(0).randn(66150).astype(np.float32); w/=np.abs(w).max()
import onnxruntime as ort
lm=logmel(torch.tensor(w)[None]).numpy(); print(lm.shape)
s=ort.InferenceSession(WEB+'/ort/siren_cnn.onnx'); print(s.run(None,{'lm':lm})[0], torch.sigmoid(siren_model(torch.tensor(w)[None])).item())
# The page loads models as base64 JSON (some static hosts do not serve .onnx files).
import base64
for n,src in [('siren_cnn',WEB+'/ort/siren_cnn.onnx'),('yolo',REPO+'/camera_fusion/models/emergency_yolov8n.onnx')]:
    b=open(src,'rb').read(); json.dump({'model':n,'bytes':len(b),'b64':base64.b64encode(b).decode()},open(WEB+f'/ort/{n}.onnx.json','w'))
if os.path.exists(WEB+'/ort/siren_cnn.onnx'): os.remove(WEB+'/ort/siren_cnn.onnx')
