"""V-JEPA 2 helpers: read frames, encode a clip, predict the next clip's features.

The encoder sees only the context clip. The predictor is then asked for the
token positions that follow it (the next 16 frames), so nothing from the
future reaches the encoder.
"""
import av
import numpy as np
import torch
from transformers import AutoVideoProcessor, VJEPA2Model

MODEL = "facebook/vjepa2-vitl-fpc64-256"
FRAMES = 16          # frames per clip given to the model
STRIDE = 4           # every 4th frame, about 2 s at 30 fps


def frames(path, where):
    """FRAMES frames at STRIDE from the start ('head') or the end ('tail') of a video."""
    with av.open(path) as c:
        imgs = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    if not imgs:
        raise ValueError(f"no decodable frames in {path}")
    need = FRAMES * STRIDE
    if len(imgs) < need:
        idx = np.linspace(0, len(imgs) - 1, FRAMES).round().astype(int)
    elif where == "head":
        idx = np.arange(0, need, STRIDE)
    else:
        idx = np.arange(len(imgs) - need, len(imgs), STRIDE)
    return np.stack([imgs[i] for i in idx])          # (T, H, W, 3)


class VJ:
    def __init__(self, device):
        self.dev = device
        self.proc = AutoVideoProcessor.from_pretrained(MODEL)
        self.m = VJEPA2Model.from_pretrained(MODEL).to(device).eval()

    def pixels(self, clips):
        return self.proc(list(clips), return_tensors="pt")["pixel_values_videos"].to(self.dev)

    @torch.no_grad()
    def encode(self, clips):
        """Token features (B, N, D) of each clip, encoded alone."""
        return self.m(self.pixels(clips), skip_predictor=True).last_hidden_state

    @torch.no_grad()
    def predict_next(self, ctx_tokens):
        """Predicted tokens for the clip after the context: positions N..2N-1."""
        B, N, _ = ctx_tokens.shape
        cm = [torch.arange(N, device=self.dev).unsqueeze(0).repeat(B, 1)]
        tm = [torch.arange(N, 2 * N, device=self.dev).unsqueeze(0).repeat(B, 1)]
        return self.m.predictor(encoder_hidden_states=ctx_tokens, context_mask=cm,
                                target_mask=tm).last_hidden_state
