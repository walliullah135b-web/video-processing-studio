"""Exports the core of Demucs htdemucs (everything except STFT/iSTFT) to ONNX for the browser.

The browser computes the STFT, runs this network, then the iSTFT, exactly as Demucs does in
PyTorch (validated by tools/validate_demucs.py). Output: vocals stem only (speech).
Run with the studio venv:  python tools/export_demucs.py <models_torch_hub_dir> <out.onnx>
"""
import sys
import torch
from demucs.pretrained import get_model

torch.backends.mha.set_fastpath_enabled(False)   # exportable attention
torch.hub.set_dir(sys.argv[1])
bag = get_model("htdemucs")
m = bag.models[0] if hasattr(bag, "models") else bag
m.eval()
VOC = m.sources.index("vocals")
L = int(m.segment * m.samplerate)           # 343980 samples = 7.8 s
T = -(-L // m.hop_length)                   # 336 STFT frames


class Core(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mix, mag):
        m = self.m
        x = mag
        B, C, Fq, Tt = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)
        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)
        if m.crosstransformer:
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = m.channel_upsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = x.reshape(b, c, f * t)
                x = m.channel_downsampler(x)
                x = x.reshape(b, -1, f, t)
                xt = m.channel_downsampler_t(xt)
        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)
        S = len(m.sources)
        x = x.view(B, S, -1, Fq, Tt)
        x = x * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, mix.shape[-1])
        xt = xt * stdt[:, None] + meant[:, None]
        # vocals only: spectral branch (4 = 2 channels x re/im) and time branch (2 channels)
        return x[:, VOC], xt[:, VOC]


core = Core(m).eval()
mix = torch.randn(1, 2, L)
mag = torch.randn(1, 4, m.nfft // 2, T)
with torch.no_grad():
    torch.onnx.export(core, (mix, mag), sys.argv[2], input_names=["mix", "mag"],
                      output_names=["spec", "wave"], opset_version=17, dynamo=False,
                      do_constant_folding=True)
print("exported", sys.argv[2], "L", L, "T", T, "nfft", m.nfft, "hop", m.hop_length,
      "sources", m.sources)
