import json
import os
import re
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
WEIGHTS = Path(os.environ.get("WEIGHTS_PATH", ROOT / "weights" / "best_mobilenetv2.pt"))
RULES = next((p for p in (ROOT / "docs" / "local_recycling_rules.md", APP_DIR / "local_recycling_rules.md")
              if p.exists()), None)
THRESHOLD = json.loads((APP_DIR / "config.json").read_text())["confidence_threshold"]
TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_rules(text):
    rules, sources, hazards, section = {}, [], [], ""
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:]
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 5 and cells[0] not in ("Class", "---"):
                rules[cells[0].lower()] = dict(zip(("status", "prep", "contamination", "source"), cells[1:]))
        elif re.match(r"- \[E\d\] ", line):
            sources.append(line)
        elif section.startswith("Never treat") and line.startswith("- "):
            hazards.append(line)
    return rules, sources, hazards


def load_model():
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["classes"]


if RULES is None:
    raise FileNotFoundError("local_recycling_rules.md not found")
RULE_TABLE, SOURCES, HAZARDS = load_rules(RULES.read_text(encoding="utf-8"))
MODEL, CLASSES = load_model()


def advice(label, confidence):
    warning = "\n\n**Batteries, electronics, syringes, broken glass and chemicals need separate handling.**"
    if confidence < THRESHOLD:
        return ("## ⚠️ Unsure\nPlease retake the photo in better lighting against a plain background, "
                "or check local waste signage." + warning)
    rule = RULE_TABLE[label]
    text = (f"## {label.title()} ({confidence:.0%})\n"
            f"- **Recyclable:** {rule['status']}\n"
            f"- **Preparation:** {rule['prep']}\n"
            f"- **Contamination:** {rule['contamination']}\n\n"
            f"Source: {rule['source']}\n" + "\n".join(SOURCES))
    if label == "trash":
        return text + "\n\n**Never treat as ordinary trash:**\n" + "\n".join(HAZARDS)
    return text + warning


def predict(image):
    if image is None:
        return None, ""
    rgb = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.BICUBIC)
    with torch.no_grad():
        probs = MODEL(TF(rgb).unsqueeze(0)).softmax(1)[0]
    confidence, index = probs.max(0)
    scores = {c: float(p) for c, p in zip(CLASSES, probs)}
    return scores, advice(CLASSES[int(index)], float(confidence))


with gr.Blocks(title="EcoSort AI", analytics_enabled=False, delete_cache=(600, 600)) as demo:
    gr.Markdown("# ♻️ EcoSort AI\nUpload or take a photo of **one** waste item.\n\n"
                "Privacy: the app does not keep or log your photos; temporary files are deleted periodically. "
                "Do not photograph faces or personal documents. Rules are based on US EPA guidance; "
                "local rules may differ.")
    with gr.Row():
        image = gr.Image(type="pil", sources=["upload", "webcam"], label="Photo")
        with gr.Column():
            scores = gr.Label(num_top_classes=3, label="Model scores")
            result = gr.Markdown()
    image.change(predict, image, [scores, result])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("GRADIO_SHARE") == "1")
