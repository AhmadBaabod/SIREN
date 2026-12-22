# export_v2_models.py · puts the v2 models on the website and in the repo in parts under 3.5 MB.
# Run from anywhere: python website/tools/export_v2_models.py
#   website/ort/omar_siren_v2.onnx.json         siren v2 (Part 1 CNN retrained), same input as omar_siren.onnx.json
#   website/ort/yolo_v2.onnx.json + .partN.json camera v2 (YOLOv8n), base64 in parts; index.html joins them
#   camera_fusion/models/emergency_yolov8n_v2.onnx.partN, .pt.partN   binary parts; camera.py joins the .onnx
import os, sys, json, base64, math
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WEB, CAM = os.path.join(REPO, "website"), os.path.join(REPO, "camera_fusion", "models")
PART = 3_400_000

# siren v2 -> ONNX (same wrapper as export_omar_siren.py: input = power_to_db(mel, ref=max), output = p)
os.environ["SIREN_AUDIO_WEIGHTS"] = "siren_cnn_v2.pt"
sys.path.insert(0, REPO)
import torch
from detector import audio_model as am
assert am.WEIGHTS == "siren_cnn_v2.pt"
class Wrap(torch.nn.Module):
    def __init__(s, m, mu, sd): super().__init__(); s.m = m; s.mu = mu; s.sd = sd
    def forward(s, db): return torch.sigmoid(s.m((db - s.mu) / s.sd)).reshape(1)
w = Wrap(am._model, am._norm["mean"], am._norm["std"]).eval()
out = os.path.join(WEB, "ort", "omar_siren_v2.onnx")
torch.onnx.export(w, torch.zeros(1, 1, 128, 130), out, input_names=["db"], output_names=["p"], opset_version=13, dynamo=False)
b = open(out, "rb").read(); os.remove(out)
json.dump({"model": "omar_siren_v2", "bytes": len(b), "b64": base64.b64encode(b).decode()}, open(out + ".json", "w"))
print("siren v2 onnx", len(b), "bytes")

# camera v2 -> website parts (base64 text split into pieces)
onnx = open(os.path.join(CAM, "emergency_yolov8n_v2.onnx"), "rb").read()
b64 = base64.b64encode(onnx).decode(); n = math.ceil(len(b64) / PART)
for i in range(n):
    json.dump({"part": i, "b64": b64[i * PART:(i + 1) * PART]}, open(os.path.join(WEB, "ort", f"yolo_v2.onnx.part{i}.json"), "w"))
json.dump({"model": "yolo_v2", "bytes": len(onnx), "parts": n}, open(os.path.join(WEB, "ort", "yolo_v2.onnx.json"), "w"))
print("camera v2 website parts", n)

# camera v2 -> repo binary parts (camera.py joins the .onnx on first use)
for name in ["emergency_yolov8n_v2.onnx", "emergency_yolov8n_v2.pt"]:
    data = open(os.path.join(CAM, name), "rb").read(); k = math.ceil(len(data) / PART)
    for i in range(k):
        open(os.path.join(CAM, f"{name}.part{i}"), "wb").write(data[i * PART:(i + 1) * PART])
    print(name, k, "parts")
