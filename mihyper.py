"""Inference for the CVPR MI-Hyper fold-0 checkpoint."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MIHyper(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(768, 256), nn.ReLU())
        self.attention_v = nn.Linear(256, 128)
        self.attention_u = nn.Linear(256, 128)
        self.text_encoder = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256), nn.GELU())
        self.morphology_encoder = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256), nn.GELU())
        self.task_encoder = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.LayerNorm(256))
        self.class_encoder = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.LayerNorm(256))
        self.query_head = nn.Linear(256, 128)
        self.class_head = nn.Linear(256, 257, bias=False)
        self.dual_class_adapter = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 256))
        self.morphology_gate = nn.Sequential(nn.LayerNorm(1033), nn.Linear(1033, 128), nn.GELU(), nn.Linear(128, 1))

    @torch.inference_mode()
    def generate_name_only(self, context, names):
        """The checkpoint's exact zero-morphology path used for this endpoint."""
        task = self.text_encoder(context.reshape(1, 768))
        classes = self.text_encoder(names)
        mean = classes.mean(dim=0, keepdim=True)
        query = self.query_head(self.task_encoder(torch.cat([task, mean], dim=-1)))
        rows = torch.cat([task.expand_as(classes), classes, mean.expand_as(classes)], dim=-1)
        head = self.class_head(self.class_encoder(rows))
        head = head - head.mean(dim=0, keepdim=True)
        return dict(query=query, classifier_weight=head[:, :-1], classifier_bias=head[:, -1])

    @torch.inference_mode()
    def predict_bag(self, features, weights):
        hidden = self.projection(torch.as_tensor(features, dtype=torch.float32))
        gates = self.attention_v(hidden).tanh() * self.attention_u(hidden).sigmoid()
        attention = F.linear(gates, weights["query"]).squeeze(-1).softmax(dim=0)
        logits = F.linear(attention @ hidden, weights["classifier_weight"], weights["classifier_bias"])
        return logits.softmax(dim=0).numpy(), attention.numpy()


def encode_prompt(context, classes, live_encoder=None):
    """Cached entries are keyed by exact text. Supply the official encoder for new text."""
    texts = [context, *classes]
    if live_encoder is not None:
        with torch.inference_mode():
            vectors = live_encoder.encode_text(live_encoder.tokenizer(texts), normalize=True).cpu()
    else:
        canonical = json.loads(Path("data/prompt.json").read_text(encoding="utf-8"))
        bank = [canonical["context"], *canonical["class_prompts"]]
        with np.load("data/prompt-embeddings.npz", allow_pickle=False) as cache:
            if any(item not in bank for item in texts):
                raise ValueError("New text requires the official CONCH-Z text encoder (see README).")
            vectors = torch.from_numpy(cache["vectors"][[bank.index(item) for item in texts]])
    return vectors[0], vectors[1:]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def feature_archive(directory, spec):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / spec["name"]
    if path.exists() and sha256(path) == spec["sha256"]:
        return path
    temporary = path.with_suffix(".partial")
    url = "https://github.com/lingxitong/MI-Hyper/releases/download/esca-fold0-v1/" + spec["name"]
    with urlopen(url, timeout=120) as source, temporary.open("wb") as destination:
        copyfileobj(source, destination, length=2**20)
    if sha256(temporary) != spec["sha256"]:
        raise IOError(f"Feature checksum mismatch: {path.name}")
    temporary.replace(path)
    return path
