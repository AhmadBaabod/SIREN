# export_omar_siren.py · exports Part 1's siren CNN (Omar) for the website's video checker.
# Run: python website/tools/export_omar_siren.py
import os, sys, json, base64
REPO=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..')); WEB=os.path.join(REPO,'website')
sys.path.insert(0, REPO)
import numpy as np, torch, librosa
from detector import audio_model as am
class Wrap(torch.nn.Module):
    def __init__(s, m, mu, sd): super().__init__(); s.m=m; s.mu=mu; s.sd=sd
    def forward(s, db):                       # db: (1,1,128,130) power_to_db(mel, ref=max)
        return torch.sigmoid(s.m((db-s.mu)/s.sd)).reshape(1)
w=Wrap(am._model, am._norm['mean'], am._norm['std']).eval()
out=os.path.join(WEB,'ort','omar_siren.onnx')
torch.onnx.export(w, torch.zeros(1,1,128,130), out, input_names=['db'], output_names=['p'], opset_version=13, dynamo=False)
b=open(out,'rb').read(); json.dump({'model':'omar_siren','bytes':len(b),'b64':base64.b64encode(b).decode()}, open(out+'.json','w')); os.remove(out)
fb=librosa.filters.mel(sr=am.SR, n_fft=2048, n_mels=128)
rows=[]
for r in fb:
    nz=np.nonzero(r)[0]; a,b2=int(nz[0]),int(nz[-1])+1; rows.append([a,[float(f'{v:.7g}') for v in r[a:b2]]])
json.dump(rows, open(os.path.join(WEB,'ort','mel128.json'),'w'), separators=(',',':'))
print('ok', len(b))
