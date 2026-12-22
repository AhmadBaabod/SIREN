import json, os
import numpy as np, torch, torch.nn as nn, librosa

SR = 22050
LEN = 3 * SR
_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')  # detector/models (was ../models in the zip)

class SirenCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out = nn.Linear(128, 1)
    def forward(self, x):
        return self.out(self.pool(self.features(x)).flatten(1))

_model = SirenCNN()
# v2 (retrained with horns, dogs, music, children as "not siren", see camera_fusion/v2/) is used when present;
# set SIREN_AUDIO_WEIGHTS=siren_cnn.pt to use Omar's original v1.
WEIGHTS = os.environ.get('SIREN_AUDIO_WEIGHTS') or ('siren_cnn_v2.pt' if os.path.exists(os.path.join(_DIR, 'siren_cnn_v2.pt')) else 'siren_cnn.pt')
_model.load_state_dict(torch.load(os.path.join(_DIR, WEIGHTS), map_location='cpu'))
_model.eval()
_norm = json.load(open(os.path.join(_DIR, 'norm.json')))

def score_audio(window):
    """window: 1-D array, mono, 22,050 Hz, about 3 seconds.
    Returns the siren confidence, a number from 0 to 1."""
    x = np.asarray(window, dtype=np.float32)
    if len(x) < LEN:
        x = np.pad(x, (0, LEN - len(x)))
    x = x[:LEN]
    m = librosa.power_to_db(librosa.feature.melspectrogram(y=x, sr=SR, n_mels=128), ref=np.max)
    m = (m - _norm['mean']) / _norm['std']
    with torch.no_grad():
        p = torch.sigmoid(_model(torch.tensor(m, dtype=torch.float32)[None, None]))
    return float(p.item())
