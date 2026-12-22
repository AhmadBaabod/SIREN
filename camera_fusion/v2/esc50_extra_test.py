# Extra test, run after the one-time test (appended to the Colab notebook session, same variables):
# siren v1 and v2 on ESC-50, all 2,000 clips (40 sirens), never used to train either model. Middle 3 s of each clip.
# Result: results/esc50_all_siren_v1_v2.json
import subprocess, sys
try:
    from datasets import load_dataset, Audio
except Exception:
    subprocess.run([sys.executable,"-m","pip","install","-q","datasets"],check=True); from datasets import load_dataset, Audio
ds = load_dataset("ashraq/esc50", split="train").cast_column("audio", Audio(decode=False))
W, lab, cat = [], [], []
for ex in ds:
    y, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32", always_2d=True); y = y.mean(axis=1)
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    y = librosa.util.fix_length(y, size=5 * SR); s0 = (len(y) - WIN) // 2
    W.append(y[s0:s0 + WIN]); lab.append(int(ex["category"] == "siren")); cat.append(ex["category"])
lab, cat = np.array(lab), np.array(cat); out = {"n": len(lab), "sirens": int(lab.sum())}
for name, sc in SIREN.items():
    p = sc.batch(W); out[name] = metrics(lab, p)
    out[name]["flagged"] = {c: round(float((p[cat == c] >= 0.5).mean()), 3) for c in ["siren", "car_horn", "engine", "train", "church_bells", "dog", "crying_baby", "rooster", "airplane", "helicopter", "vacuum_cleaner", "chainsaw", "hand_saw"]}
json.dump(out, open(f"{RES}/esc50_all_siren_v1_v2.json", "w"), indent=1)
print("ESC50_DONE", json.dumps({k: (v if k in ("n","sirens") else {kk: v[kk] for kk in ("accuracy","precision","recall","F1","roc_auc")}) for k, v in out.items()}))
print("FLAGGED_V1", out["v1"]["flagged"]); print("FLAGGED_V2", out["v2"]["flagged"])
