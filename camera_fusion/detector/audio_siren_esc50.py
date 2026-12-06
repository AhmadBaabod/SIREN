# Student 2 · stand-in siren model (CNN on ESC-50). The app prefers Student 1's detector/audio.py when it exists.
import os
import numpy as np, torch, torch.nn as nn, librosa
HERE = os.path.dirname(os.path.abspath(__file__))
SR, WIN_S = 22050, 3
WIN = SR * WIN_S
DEVICE = "cpu"
MEL_FB = torch.tensor(librosa.filters.mel(sr=SR, n_fft=1024, n_mels=64, fmax=8000), dtype=torch.float32)


def logmel(x):                                             # x: (B, samples) tensor → (B, 1, 64, frames)
    spec = torch.stft(x, n_fft=1024, hop_length=512, window=torch.hann_window(1024, device=x.device), return_complex=True).abs() ** 2
    mel = torch.matmul(MEL_FB.to(x.device), spec)
    return torch.log(mel + 1e-6).unsqueeze(1)


class SirenCNN(nn.Module):
    def __init__(self):
        super().__init__()
        chans, layers = [1, 16, 32, 64, 64], []
        for a, b in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(64, 1)
        self.register_buffer("mu", torch.zeros(1)); self.register_buffer("sd", torch.ones(1))
    def forward(self, wave):                                # wave: (B, samples)
        x = (logmel(wave) - self.mu) / self.sd               # normalised with TRAIN statistics
        return self.head(self.features(x).mean(dim=(2, 3))).squeeze(1)   # global average pooling → logit

siren_model = SirenCNN()
siren_model.load_state_dict(torch.load(os.path.join(HERE, "..", "models", "siren_cnn_esc50.pt"), map_location="cpu"))
siren_model.eval()


@torch.no_grad()
def siren_probs(waves):
    return torch.sigmoid(siren_model(torch.tensor(np.stack(waves), dtype=torch.float32).to(DEVICE))).cpu().numpy()


def score_audio(window):
    # 3 s of mono audio at 22,050 Hz (numpy) → probability of a siren (0–1). Same interface as Student 1's model.
    w = np.asarray(window, dtype=np.float32)
    if len(w) < SR // 2 or np.abs(w).max() < 1e-4:
        return 0.0
    w = np.pad(w, (0, max(0, WIN - len(w))))[-WIN:]
    return float(siren_probs([w / (np.abs(w).max() + 1e-6)])[0])
