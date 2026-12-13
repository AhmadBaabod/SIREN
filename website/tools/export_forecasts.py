# export_forecasts.py · regenerates website data. Run from anywhere: python website/tools/export_forecasts.py
import os
REPO=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..'))
WEB=os.path.join(REPO,'website')
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,REPO+'/smart_route_advisor')
from src import app_logic as al, config
from src.forecasting import load_forecaster, predict_traffic
data, stamps = al.load_history()
sensors = al.load_sensors().sort_values('model_index')
edges = pd.read_csv(REPO+'/smart_route_advisor/data/processed/edges.csv')
model = load_forecaster('mtgnn', device='cpu')
days = ['2012-06-18','2012-06-20','2012-06-22']
wins=[]
r1=lambda a: [[round(float(x),2) for x in row] for row in a]
for d in days:
    for h in range(6,22):
        ts = pd.Timestamp(f'{d} {h:02d}:00'); t = al.locate_window_end(stamps, ts)
        w = al.get_window(data, t)
        f = np.asarray(predict_traffic(w, ts, model=model), float)
        fut = np.array(data[t+1:t+13,:,0], float)
        wins.append({'t':str(ts),'split':al.split_of(t,len(data)),'obs':r1(w),'pred':r1(f),'actual':r1(fut)})
    print(d, flush=True)
sid=sensors.sensor_id.astype(int).tolist()
out={'sensors':[[int(r.sensor_id),float(r.latitude),float(r.longitude)] for r in sensors.itertuples()],
     'edges':[[sid.index(int(r.source_sensor)),sid.index(int(r.target_sensor)),round(float(r.distance_m),1),int(bool(r.in_forecast_graph))] for r in edges.itertuples()],
     'windows':wins}
json.dump(out,open(WEB+'/data.json','w'),separators=(',',':'))
# reference routes for checking JS
from src.route_advisor import recommend_route
ref=[]
import random; random.seed(1)
for wi in [0,11,20,35]:
    W=wins[wi]; ts=pd.Timestamp(W['t']); t=al.locate_window_end(stamps,ts); w=al.get_window(data,t)
    full=np.array(W['pred'])
    for _ in range(6):
        o,dd=random.sample(sid,2)
        r=recommend_route(o,dd,w,ts,15,forecaster=lambda a,b,h: full[h//5-1])
        ref.append({'wi':wi,'o':o,'d':dd,'b':r['baseline'].get('estimated_time_min') if r['baseline']['status']=='ok' else None,
                    'm':r['mtgnn'].get('estimated_time_min') if r['mtgnn']['status']=='ok' else None,'route':r['mtgnn'].get('route')})
W=wins[11]; ts=pd.Timestamp(W['t']); t=al.locate_window_end(stamps,ts); w=al.get_window(data,t); full=np.array(W['pred'])
r=recommend_route(760650,773916,w,ts,15,forecaster=lambda a,b,h: full[h//5-1])
print(W['t'], r['comparison'])
json.dump(ref,open(WEB+'/ref.json','w'))
