"""Frozen image / text encoders. Heavy dependencies are imported lazily so the
rest of the package (KG, gates, metrics) works without torch.

Two backends:
  biomedclip : image+text towers, enables zero-shot KG-node matching
  xrv        : torchxrayvision DenseNet-121 features (image only)
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
PROMPT = "chest x-ray showing {}"


def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("This step needs PyTorch. Install it first (see README)") from e


class BiomedCLIPEncoder:
    def __init__(self, device: str | None = None):
        _require_torch()
        import torch
        try:
            import open_clip
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install open_clip_torch transformers") from e
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
        self.tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_ID)
        self.model.to(self.device).eval()

    @property
    def name(self) -> str:
        return "biomedclip"

    def encode_images(self, paths: Sequence[str], batch_size: int = 64, progress: bool = True) -> np.ndarray:
        from PIL import Image
        feats: List[np.ndarray] = []
        rng = range(0, len(paths), batch_size)
        if progress:
            try:
                from tqdm import tqdm
                rng = tqdm(rng, desc="encode images")
            except ImportError:
                pass
        with self.torch.no_grad():
            for i in rng:
                batch = [self.preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]]
                x = self.torch.stack(batch).to(self.device)
                f = self.model.encode_image(x)
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.cpu().numpy())
        return np.concatenate(feats)

    def encode_texts(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        with self.torch.no_grad():
            tok = self.tokenizer(texts, context_length=256).to(self.device)
            f = self.model.encode_text(tok)
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy()


class XRVEncoder:
    """torchxrayvision DenseNet-121 (weights 'densenet121-res224-all')."""

    def __init__(self, weights: str = "densenet121-res224-all", device: str | None = None):
        _require_torch()
        import torch
        try:
            import torchxrayvision as xrv
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install torchxrayvision") from e
        self.torch, self.xrv = torch, xrv
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = xrv.models.DenseNet(weights=weights).to(self.device).eval()

    @property
    def name(self) -> str:
        return "xrv"

    def encode_images(self, paths: Sequence[str], batch_size: int = 64, progress: bool = True) -> np.ndarray:
        import skimage.io
        import torchvision
        tfm = torchvision.transforms.Compose([self.xrv.datasets.XRayCenterCrop(),
                                              self.xrv.datasets.XRayResizer(224)])
        feats: List[np.ndarray] = []
        with self.torch.no_grad():
            for i in range(0, len(paths), batch_size):
                imgs = []
                for p in paths[i:i + batch_size]:
                    im = skimage.io.imread(p)
                    if im.ndim == 3:
                        im = im[..., 0]
                    im = self.xrv.datasets.normalize(im, 255)[None, ...]
                    imgs.append(tfm(im))
                x = self.torch.from_numpy(np.stack(imgs)).float().to(self.device)
                f = self.model.features2(x)
                feats.append(f.cpu().numpy())
        return np.concatenate(feats)


def get_encoder(name: str, device: str | None = None):
    if name == "biomedclip":
        return BiomedCLIPEncoder(device)
    if name == "xrv":
        return XRVEncoder(device=device)
    raise ValueError(f"unknown encoder {name!r}; choose biomedclip or xrv")
