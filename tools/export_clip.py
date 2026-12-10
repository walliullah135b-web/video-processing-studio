"""Exports CLIP ViT-B/32 vision tower (+projection) to ONNX, quantizes it to int8, and writes the
two class text embeddings (woman / man prompt ensembles) to JSON for the browser."""
import json, sys, torch
from transformers import CLIPModel, CLIPProcessor
src, out_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3])               # backend dir, for the prompt lists
from app.vision import WOMAN_PROMPTS, MAN_PROMPTS
m = CLIPModel.from_pretrained(src).eval(); p = CLIPProcessor.from_pretrained(src)

class Vision(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, pixel_values):
        e = s.m.get_image_features(pixel_values=pixel_values)
        e = e if isinstance(e, torch.Tensor) else e.pooler_output
        return e / e.norm(dim=-1, keepdim=True)

torch.onnx.export(Vision(m), (torch.randn(2, 3, 224, 224),), f"{out_dir}/clip_vision_fp32.onnx",
                  input_names=["pixel_values"], output_names=["embeds"], opset_version=17,
                  dynamic_axes={"pixel_values": {0: "n"}, "embeds": {0: "n"}}, dynamo=False)
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(f"{out_dir}/clip_vision_fp32.onnx", f"{out_dir}/clip_vision_int8.onnx",
                 weight_type=QuantType.QUInt8)
with torch.no_grad():
    t = p(text=WOMAN_PROMPTS + MAN_PROMPTS, return_tensors="pt", padding=True)
    e = m.get_text_features(**t); e = e if isinstance(e, torch.Tensor) else e.pooler_output
    e = e / e.norm(dim=-1, keepdim=True); nw = len(WOMAN_PROMPTS)
    cls = torch.stack([e[:nw].mean(0), e[nw:].mean(0)]); cls = cls / cls.norm(dim=-1, keepdim=True)
json.dump({"classes": ["woman", "man"], "logit_scale": 100.0, "embeds": cls.tolist(),
           "woman_prompts": WOMAN_PROMPTS, "man_prompts": MAN_PROMPTS,
           "mean": p.image_processor.image_mean, "std": p.image_processor.image_std},
          open(f"{out_dir}/clip_classes.json", "w"))
print("ok")
