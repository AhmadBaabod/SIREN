"""Entry point the alert screen looks for (camera_fusion/app/alert_screen.py loads detector/audio.py by path).
It re-exports Omar's score_audio from audio_model.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_model import score_audio, SR, LEN  # noqa: E402,F401
