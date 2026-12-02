"""SIFT + BoVW extractor (mục 4.2).

Từ điển visual words (mặc định 128 cụm) học bằng K-Means chỉ trên descriptor của Gallery.
Hỗ trợ chuẩn hóa L2 (tùy chọn TF-IDF weighting) và chính sách zero_vector cho ảnh không có keypoint.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfTransformer

from src.features.base import BaseFeatureExtractor

logger = logging.getLogger(__name__)


def _to_grayscale(image: Any, max_side: int | None = 512) -> np.ndarray:
    """Ảnh xám uint8; ndarray nhận uint8 hoặc float hữu hạn trong [0, 1], RGB/RGBA."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_img:
            arr = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    elif isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L"), dtype=np.uint8)
    elif isinstance(image, np.ndarray):
        if np.issubdtype(image.dtype, np.floating):
            if not np.isfinite(image).all() or np.any(image < 0) or np.any(image > 1):
                raise ValueError("Float image values must be finite and in [0, 1].")
            image = np.rint(image * 255).astype(np.uint8)
        elif image.dtype != np.uint8:
            raise TypeError("Image ndarray must have dtype uint8 or floating point in [0, 1].")
        if image.ndim == 2:
            arr = image
        elif image.ndim == 3 and image.shape[2] == 3:
            arr = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif image.ndim == 3 and image.shape[2] == 4:
            arr = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        else:
            raise ValueError(f"Unsupported ndarray shape for image: {image.shape}")
    else:
        raise TypeError(f"Unsupported image input type: {type(image)}")

    if max_side is not None and max_side > 0:
        h, w = arr.shape[:2]
        longest = max(h, w)
        if longest > max_side:
            scale = max_side / float(longest)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return arr


class SIFTBoVWExtractor(BaseFeatureExtractor):
    """Bộ trích xuất đặc trưng SIFT + Bag of Visual Words (BoVW)."""

    name = "sift_bovw"

    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})
        self.vocabulary_size: int = int(self.config.get("vocabulary_size", 128))
        self.kmeans_random_state: int = int(self.config.get("kmeans_random_state", 42))
        self.final_norm: str = str(self.config.get("final_norm", "L2"))
        self.empty_image_policy: str = str(self.config.get("empty_image_policy", "zero_vector"))
        self.nfeatures: int = int(self.config.get("nfeatures", 500))
        self.max_side: int | None = self.config.get("max_side", 512)
        self.use_tfidf: bool = bool(self.config.get("use_tfidf", True))

        self.kmeans: MiniBatchKMeans | None = None
        self.tfidf: TfidfTransformer | None = None
        self._is_fitted: bool = False

    def _create_sift(self) -> cv2.SIFT:
        return cv2.SIFT_create(nfeatures=self.nfeatures)

    def _detect_descriptors(self, image: Any) -> np.ndarray | None:
        gray = _to_grayscale(image, max_side=self.max_side)
        sift = self._create_sift()
        _, descriptors = sift.detectAndCompute(gray, None)
        return descriptors

    def _descriptors_to_histogram(self, descriptors: np.ndarray | None) -> np.ndarray:
        assert self.kmeans is not None
        hist = np.zeros(self.vocabulary_size, dtype=np.float32)
        if descriptors is None or len(descriptors) == 0:
            return hist
        words = self.kmeans.predict(descriptors.astype(np.float64))
        counts = np.bincount(words, minlength=self.vocabulary_size)
        hist[:] = counts.astype(np.float32)
        return hist

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        if self.final_norm.upper() == "L2":
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec = vec / norm
        return vec.astype(np.float32, copy=False)

    def fit(self, images: list) -> "SIFTBoVWExtractor":
        """Học từ điển K-Means (và IDF nếu bật use_tfidf) chỉ trên tập ảnh Gallery."""
        if not images:
            raise ValueError("Danh sách ảnh truyền vào fit() không được rỗng.")

        all_descriptors: list[np.ndarray] = []
        per_image_descriptors: list[np.ndarray | None] = []

        for idx, img in enumerate(images):
            desc = self._detect_descriptors(img)
            per_image_descriptors.append(desc)
            if desc is not None and len(desc) > 0:
                all_descriptors.append(desc.astype(np.float64))
            else:
                logger.warning("Gallery image index %d has 0 SIFT keypoints.", idx)

        if not all_descriptors:
            raise RuntimeError("Không trích xuất được SIFT descriptor nào từ tập Gallery.")

        stacked = np.vstack(all_descriptors)
        if len(stacked) < self.vocabulary_size:
            raise ValueError(
                f"Tổng số SIFT descriptors ({len(stacked)}) nhỏ hơn vocabulary_size ({self.vocabulary_size})."
            )

        self.kmeans = MiniBatchKMeans(
            n_clusters=self.vocabulary_size,
            random_state=self.kmeans_random_state,
            batch_size=min(int(self.config.get("kmeans_batch_size", 1024)), len(stacked)),
            n_init=int(self.config.get("kmeans_n_init", 10)),
            max_iter=int(self.config.get("kmeans_max_iter", 300)),
        )
        self.kmeans.fit(stacked)

        if self.use_tfidf:
            raw_hists = np.vstack(
                [self._descriptors_to_histogram(desc) for desc in per_image_descriptors]
            )
            norm_arg = "l2" if self.final_norm.upper() == "L2" else None
            self.tfidf = TfidfTransformer(norm=norm_arg, use_idf=True, smooth_idf=True)
            self.tfidf.fit(raw_hists)
        else:
            self.tfidf = None

        self._is_fitted = True
        return self

    def extract(self, image) -> np.ndarray:
        """Trích xuất vector BoVW float32 shape (vocabulary_size,) đã chuẩn hóa L2."""
        if not self._is_fitted or self.kmeans is None:
            raise RuntimeError("SIFTBoVWExtractor chưa được fit() hoặc load().")

        desc = self._detect_descriptors(image)
        if desc is None or len(desc) == 0:
            msg = "Ảnh đầu vào không có SIFT keypoint; trả về zero_vector theo cấu hình."
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
            if self.empty_image_policy == "zero_vector":
                return np.zeros(self.vocabulary_size, dtype=np.float32)
            raise ValueError(msg)

        hist = self._descriptors_to_histogram(desc)
        if self.use_tfidf and self.tfidf is not None:
            vec = self.tfidf.transform(hist.reshape(1, -1)).toarray().astype(np.float32)[0]
            return self._normalize(vec)
        return self._normalize(hist)

    def extract_batch(self, images: list) -> np.ndarray:
        """Trả về ma trận float32 shape (N, vocabulary_size)."""
        if not images:
            return np.empty((0, self.vocabulary_size), dtype=np.float32)
        return np.vstack([self.extract(img) for img in images]).astype(np.float32, copy=False)

    def save(self, path: Path) -> None:
        if not self._is_fitted or self.kmeans is None:
            raise RuntimeError("Không thể save() khi SIFTBoVWExtractor chưa được fit().")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config,
            "vocabulary_size": self.vocabulary_size,
            "kmeans_random_state": self.kmeans_random_state,
            "final_norm": self.final_norm,
            "empty_image_policy": self.empty_image_policy,
            "nfeatures": self.nfeatures,
            "max_side": self.max_side,
            "use_tfidf": self.use_tfidf,
            "kmeans": self.kmeans,
            "tfidf": self.tfidf,
        }
        joblib.dump(payload, target)

    def load(self, path: Path) -> "SIFTBoVWExtractor":
        payload = joblib.load(Path(path))
        self.config = dict(payload["config"])
        self.vocabulary_size = int(payload["vocabulary_size"])
        self.kmeans_random_state = int(payload["kmeans_random_state"])
        self.final_norm = str(payload["final_norm"])
        self.empty_image_policy = str(payload["empty_image_policy"])
        self.nfeatures = int(payload["nfeatures"])
        self.max_side = payload["max_side"]
        self.use_tfidf = bool(payload["use_tfidf"])
        self.kmeans = payload["kmeans"]
        self.tfidf = payload["tfidf"]
        self._is_fitted = True
        return self
