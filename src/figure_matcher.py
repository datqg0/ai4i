"""Zero-parameter visual figure matcher (OpenCV ORB + 64-bit dHash) for textbook diagrams."""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FigureMatch:
    chunk_id: str
    page: int
    title: str
    score: float
    good_matches: int


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash for fast structural pre-filtering."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance_64(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def _extract_orb(img_bytes: bytes, nfeatures: int = 600) -> tuple[Optional[int], Optional[np.ndarray], Optional[np.ndarray]]:
    try:
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return None, None, None
    dhash = compute_dhash(pil_img)
    if cv2 is None:
        return dhash, None, None

    gray = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    max_side = max(h, w)
    if max_side > 960:
        scale = 960.0 / float(max_side)
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    elif min(h, w) < 240 and max_side > 0:
        scale = min(2.5, 240.0 / float(min(h, w)))
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)

    orb = cv2.ORB_create(nfeatures=nfeatures)
    kps, desc = orb.detectAndCompute(gray, None)
    if desc is None or not kps:
        return dhash, None, None
    pts = np.asarray([kp.pt for kp in kps], dtype=np.float32)
    return dhash, pts, desc


class FigureMatcher:
    """Matches cropped textbook diagrams against pre-indexed figure descriptors using 0 neural params."""

    def __init__(self, index_dir: Path, enabled: bool = True) -> None:
        self.enabled = enabled
        self.available = False
        self.entries: List[Dict[str, Any]] = []
        self._descriptors: List[Optional[np.ndarray]] = []
        self._keypoints: List[Optional[np.ndarray]] = []
        self._dhashes: List[int] = []

        if not enabled:
            return
        self.load(index_dir)

    def load(self, index_dir: Path) -> None:
        meta_path = index_dir / "figure_index.json"
        npz_path = index_dir / "figure_index.npz"
        if meta_path.exists() and npz_path.exists():
            try:
                entries = json.loads(meta_path.read_text(encoding="utf-8"))
                npz = np.load(str(npz_path), allow_pickle=False)
                self.entries = list(entries)
                self._descriptors = []
                self._keypoints = []
                self._dhashes = []
                for idx, entry in enumerate(self.entries):
                    d_key = f"desc_{idx}"
                    k_key = f"pts_{idx}"
                    self._descriptors.append(npz[d_key] if d_key in npz else None)
                    self._keypoints.append(npz[k_key] if k_key in npz else None)
                    self._dhashes.append(int(entry.get("dhash", 0)))
                self.available = len(self.entries) > 0
                return
            except Exception as exc:
                logger.warning("Failed to load figure_index from %s: %s", index_dir, exc)

        # Fallback: build in-memory index directly from index/figures/*.png if present
        fig_dir = index_dir / "figures"
        if fig_dir.exists():
            img_paths = sorted(
                p for p in fig_dir.iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            )
            if img_paths:
                self._index_directory(img_paths, index_dir / "chunks.jsonl")

    def _index_directory(self, img_paths: List[Path], chunks_path: Path) -> None:
        chunks_by_id: Dict[str, Dict[str, Any]] = {}
        chunks_by_page: Dict[int, List[Dict[str, Any]]] = {}
        if chunks_path.exists():
            for line in chunks_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                c = json.loads(line)
                if c.get("type") == "figure":
                    chunks_by_id[str(c.get("chunk_id", ""))] = c
                    pg = int(c.get("page_start") or c.get("page") or 0)
                    chunks_by_page.setdefault(pg, []).append(c)

        for path in img_paths:
            dhash, pts, desc = _extract_orb(path.read_bytes())
            if dhash is None:
                continue
            stem = path.stem
            chunk = chunks_by_id.get(stem)
            page = 0
            title = stem
            chunk_id = stem
            if chunk is not None:
                page = int(chunk.get("page_start") or 0)
                title = str(chunk.get("section") or stem)
            else:
                # Try matching pNNN prefix (e.g. p043-bus)
                import re

                m = re.match(r"^p0*(\d+)", stem, re.I)
                if m:
                    page = int(m.group(1))
                    cands = chunks_by_page.get(page, [])
                    if cands:
                        chunk_id = str(cands[0].get("chunk_id", stem))
                        title = str(cands[0].get("section") or stem)
            self.entries.append(
                {
                    "figure_id": stem,
                    "chunk_id": chunk_id,
                    "page": page,
                    "title": title,
                    "dhash": dhash,
                }
            )
            self._dhashes.append(dhash)
            self._keypoints.append(pts)
            self._descriptors.append(desc)

        self.available = len(self.entries) > 0

    def match_image(self, img_bytes: bytes, min_good_matches: int = 12) -> Optional[FigureMatch]:
        """Match an input diagram image against indexed textbook figures."""
        if not self.available or not self.entries:
            return None
        q_dhash, q_pts, q_desc = _extract_orb(img_bytes)
        if q_dhash is None:
            return None

        best_match: Optional[FigureMatch] = None
        best_score = 0.0

        if cv2 is not None and q_desc is not None and len(q_desc) >= 6:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            for idx, entry in enumerate(self.entries):
                ref_desc = self._descriptors[idx]
                if ref_desc is None or len(ref_desc) < 6:
                    continue
                knn = matcher.knnMatch(q_desc, ref_desc, k=2)
                good = []
                for pair in knn:
                    if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                        good.append(pair[0])
                if len(good) < min_good_matches:
                    continue

                inliers = len(good)
                ref_pts = self._keypoints[idx]
                if q_pts is not None and ref_pts is not None and len(good) >= 10:
                    src = np.float32([q_pts[m.queryIdx] for m in good]).reshape(-1, 1, 2)
                    dst = np.float32([ref_pts[m.trainIdx] for m in good]).reshape(-1, 1, 2)
                    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
                    if mask is not None:
                        inliers = int(mask.sum())

                dhash_sim = 1.0 - (hamming_distance_64(q_dhash, self._dhashes[idx]) / 64.0)
                score = float(inliers) + 4.0 * max(0.0, dhash_sim - 0.65)
                if inliers >= max(8, min_good_matches - 2) and score > best_score:
                    best_score = score
                    best_match = FigureMatch(
                        chunk_id=str(entry.get("chunk_id", "")),
                        page=int(entry.get("page", 0)),
                        title=str(entry.get("title", "")),
                        score=round(score, 3),
                        good_matches=inliers,
                    )

        # Pure dHash fallback when ORB yields nothing (or OpenCV absent) for very strong structural matches
        if best_match is None:
            for idx, entry in enumerate(self.entries):
                dist = hamming_distance_64(q_dhash, self._dhashes[idx])
                if dist <= 6:
                    sim = round(1.0 - dist / 64.0, 3)
                    if sim > best_score:
                        best_score = sim
                        best_match = FigureMatch(
                            chunk_id=str(entry.get("chunk_id", "")),
                            page=int(entry.get("page", 0)),
                            title=str(entry.get("title", "")),
                            score=sim,
                            good_matches=64 - dist,
                        )

        return best_match
