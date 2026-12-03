"""CLIP ViT-B/32 image encoder (mục 4.3).

Chỉ dùng image encoder pretrained (gói openai/CLIP), không fine-tune, không dùng text prompt
hay nhãn lớp để xếp hạng. Tiền xử lý là preprocess chính thức của checkpoint; embedding 512
chiều, chuẩn hóa L2. Checkpoint được tải một lần khi khởi tạo (cache ở ~/.cache/clip,
gói clip tự kiểm tra SHA-256) nên không tính vào thời gian index/truy vấn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import clip
import numpy as np
import torch
from PIL import Image

from src.features.base import BaseFeatureExtractor
from src.retrieval.similarity import l2_normalize


def _to_pil_rgb(image: Any) -> Image.Image:
    """Chuyển Path/str/PIL.Image/np.ndarray (gray, RGB, RGBA) sang PIL RGB."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_img:
            return pil_img.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if np.issubdtype(arr.dtype, np.floating):
            if not (np.isfinite(arr).all() and arr.min() >= 0 and arr.max() <= 1):
                raise ValueError("Ảnh float phải finite và nằm trong [0, 1].")
            arr = np.rint(arr * 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            raise TypeError("Ảnh số nguyên phải có dtype uint8.")
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image)}")


class CLIPExtractor(BaseFeatureExtractor):
    name = "clip"

    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})
        self.model_name = str(self.config.get("model_name", "ViT-B/32"))
        self.device = str(self.config.get("device", "cpu"))
        self.embedding_dim = int(self.config.get("embedding_dim", 512))
        self.model, self.preprocess = clip.load(self.model_name, device=self.device)
        self.model.eval()

    def extract(self, image) -> np.ndarray:
        """Trả về embedding float32, shape (512,), chuẩn hóa L2."""
        return self.extract_batch([image])[0]

    def extract_batch(self, images: list) -> np.ndarray:
        """Trả về ma trận float32 shape (N, 512)."""
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        batch = torch.stack([self.preprocess(_to_pil_rgb(img)) for img in images]).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_image(batch)
        # .cpu() đồng bộ GPU, nên đo latency quanh hàm này là hợp lệ.
        return l2_normalize(features.float().cpu().numpy())

    def save(self, path: Path) -> None:
        """Chỉ lưu cấu hình; trọng số pretrained không đổi nên không lưu lại."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model_name": self.model_name, "device": self.device,
                   "embedding_dim": self.embedding_dim}
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: Path) -> "CLIPExtractor":
        self.__init__(json.loads(Path(path).read_text(encoding="utf-8")))
        return self
