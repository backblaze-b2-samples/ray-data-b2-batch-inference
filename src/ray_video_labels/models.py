"""OpenCLIP zero-shot clip tags and RT-DETR keyframe boxes.

Weights are downloaded from the Hugging Face Hub at pinned revisions, as safetensors only:
nothing is unpickled, and `load_safetensors_only` refuses any other weights file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLIP_ARCH = "ViT-B-32"
CLIP_REPO = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
CLIP_REVISION = "1a25a446712ba5ee05982a381eed697ef9b435cf"
CLIP_FILE = "open_clip_model.safetensors"
DETR_REPO = "PekingU/rtdetr_r50vd"
DETR_REVISION = "df939e661d8c52e80608d1ec566561aabd25a4e7"

PROMPT = "a dashcam photo of {}."  # default prompt; --prompt sets another for other footage


def tag_prompts(template: str, labels: list[str]) -> list[str]:
    """The text CLIP scores each label with: the template with {} replaced by the label."""
    from .errors import ConfigError

    if template.count("{}") != 1:
        raise ConfigError("--prompt must contain {} exactly once, where the label goes, "
                          "for example 'a photo of {} taken by a warehouse robot.'")
    return [template.replace("{}", label) for label in labels]

# Default tag vocabulary: one top tag per group, for road and robotics footage.
DEFAULT_TAGS: dict[str, list[str]] = {
    "scene": ["a highway", "a city street", "a residential street", "a rural road", "a parking lot",
              "an intersection", "a tunnel", "a bridge"],
    "weather": ["clear weather", "fog", "rain", "snow"],
    "light": ["daytime", "dusk", "night"],
}


def load_tag_vocabulary(path: str | None) -> dict[str, list[str]]:
    from .errors import ConfigError

    if not path:
        return DEFAULT_TAGS
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot read --tags file {path}: {type(exc).__name__}") from None
    ok = (isinstance(data, dict) and data and all(
        isinstance(g, str) and isinstance(v, list) and len(v) >= 2 and all(isinstance(x, str) and x for x in v)
        for g, v in data.items()))
    if not ok:
        raise ConfigError("--tags must be a JSON object mapping each group to 2 or more labels, "
                          'for example {"scene": ["a highway", "a city street"]}')
    return data


def load_safetensors_only(path: str | Path) -> dict:
    """Load a weights file only if it is safetensors; never unpickle."""
    p = Path(path)
    if p.suffix != ".safetensors":
        raise ValueError(f"refusing to load non-safetensors weights: {p.name}")
    from safetensors.torch import load_file

    return load_file(str(p))


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no CUDA GPU is visible")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps requested but Apple MPS is not available")
    return requested


@dataclass
class Box:
    label: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float


class ModelLabeler:
    """Both models on one device. `tag(frames)` labels a clip, `boxes(frames)` its keyframes."""

    def __init__(self, device: str = "auto", tags: dict[str, list[str]] | None = None,
                 box_threshold: float = 0.5, prompt: str = PROMPT):
        import open_clip
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

        self.torch = torch
        self.device = resolve_device(device)
        self.box_threshold = box_threshold
        self.vocab = tags or DEFAULT_TAGS

        weights = hf_hub_download(CLIP_REPO, CLIP_FILE, revision=CLIP_REVISION)
        model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ARCH, pretrained=None)
        model.load_state_dict(load_safetensors_only(weights))
        self.clip = model.eval().to(self.device)
        self.clip_preprocess = preprocess
        tokenizer = open_clip.get_tokenizer(CLIP_ARCH)
        self.text = {}
        with torch.no_grad():
            for group, labels in self.vocab.items():
                tokens = tokenizer(tag_prompts(prompt, labels)).to(self.device)
                emb = self.clip.encode_text(tokens)
                self.text[group] = emb / emb.norm(dim=-1, keepdim=True)

        self.detr_processor = RTDetrImageProcessor.from_pretrained(DETR_REPO, revision=DETR_REVISION)
        self.detr = RTDetrForObjectDetection.from_pretrained(
            DETR_REPO, revision=DETR_REVISION, use_safetensors=True).eval().to(self.device)

    def tag(self, frames: list[np.ndarray]) -> list[dict]:
        from PIL import Image

        torch = self.torch
        batch = torch.stack([self.clip_preprocess(Image.fromarray(f)) for f in frames]).to(self.device)
        with torch.no_grad():
            img = self.clip.encode_image(batch)
            img = img / img.norm(dim=-1, keepdim=True)
            clip_emb = img.mean(dim=0, keepdim=True)
            clip_emb = clip_emb / clip_emb.norm(dim=-1, keepdim=True)
            out = []
            for group, labels in self.vocab.items():
                probs = (100.0 * clip_emb @ self.text[group].T).softmax(dim=-1)[0]
                best = int(probs.argmax())
                out.append({"group": group, "label": labels[best], "score": round(float(probs[best]), 4)})
        return out

    def boxes(self, frames: list[np.ndarray]) -> list[list[dict]]:
        from PIL import Image

        torch = self.torch
        images = [Image.fromarray(f) for f in frames]
        inputs = self.detr_processor(images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.detr(**inputs)
        sizes = torch.tensor([[im.height, im.width] for im in images])
        results = self.detr_processor.post_process_object_detection(
            outputs, target_sizes=sizes, threshold=self.box_threshold)
        names = self.detr.config.id2label
        per_frame = []
        for im, res in zip(images, results):
            found = []
            for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
                x0, y0, x1, y1 = (float(v) for v in box)
                found.append({"label": names[int(label)], "score": round(float(score), 4),
                              "x0": round(max(0.0, x0 / im.width), 4), "y0": round(max(0.0, y0 / im.height), 4),
                              "x1": round(min(1.0, x1 / im.width), 4), "y1": round(min(1.0, y1 / im.height), 4)})
            found.sort(key=lambda b: -b["score"])
            per_frame.append(found)
        return per_frame
