"""Three-layer settings-aware cache (query embeddings, retrieval contexts, final answers) with SQLite persistence."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _hash_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _hit_rate(hits: int, misses: int) -> float:
    total = hits + misses
    return round(hits / float(total), 4) if total > 0 else 0.0


class TieredCacheStore:
    """Thread-safe RAM LRU + optional SQLite persistent cache across 3 pipeline layers."""

    def __init__(
        self,
        state_dir: Optional[Path] = None,
        max_ram_items: int = 512,
        persist: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.state_dir = state_dir
        self.max_ram_items = max(16, int(max_ram_items))
        self.persist_enabled = bool(persist and state_dir is not None)
        self.db_path: Optional[Path] = (state_dir / "cache.sqlite") if self.persist_enabled and state_dir is not None else None
        self.settings_path: Optional[Path] = (
            (state_dir / "runtime_settings.json") if self.persist_enabled and state_dir is not None else None
        )
        self._conn: Optional[sqlite3.Connection] = None

        self._embed_ram: OrderedDict[str, Tuple[int, bytes]] = OrderedDict()
        self._retrieval_ram: OrderedDict[str, Tuple[str, List[Dict[str, Any]]]] = OrderedDict()
        self._answer_ram: OrderedDict[str, Tuple[str, str, Dict[str, Any]]] = OrderedDict()

        self.metrics: Dict[str, Dict[str, int]] = {
            "embed": {"hits": 0, "misses": 0},
            "retrieval": {"hits": 0, "misses": 0},
            "answer": {"hits": 0, "misses": 0},
        }

        if self.persist_enabled:
            self._init_db()

    def _init_db(self) -> None:
        if self.db_path is None:
            return
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=DELETE;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embed_cache (
                    q_hash TEXT PRIMARY KEY,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS retrieval_cache (
                    cache_key TEXT PRIMARY KEY,
                    settings_fp TEXT NOT NULL,
                    req_key TEXT NOT NULL,
                    chunks_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_retrieval_fp ON retrieval_cache(settings_fp, updated_at DESC)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS answer_cache (
                    cache_key TEXT PRIMARY KEY,
                    settings_fp TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    req_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_answer_fp ON answer_cache(settings_fp, kind, updated_at DESC)"
            )
            conn.commit()
            self._conn = conn
        except Exception as exc:
            logger.warning("SQLite cache disabled (falling back to RAM-only): %s", exc)
            self._conn = None
            self.persist_enabled = False

    def set_max_ram_items(self, max_items: int) -> None:
        with self._lock:
            self.max_ram_items = max(16, int(max_items))
            self._evict_lru(self._embed_ram)
            self._evict_lru(self._retrieval_ram)
            self._evict_lru(self._answer_ram)

    def _evict_lru(self, cache: OrderedDict[str, Any]) -> None:
        while len(cache) > self.max_ram_items:
            cache.popitem(last=False)

    def load_from_disk(self, max_per_layer: Optional[int] = None) -> Dict[str, int]:
        """Preload persisted entries from SQLite into RAM LRUs on startup."""
        loaded = {"embed": 0, "retrieval": 0, "answer": 0}
        with self._lock:
            if self._conn is None:
                return loaded
            limit = max(1, int(max_per_layer or self.max_ram_items))
            try:
                rows_e = self._conn.execute(
                    "SELECT q_hash, dim, vec FROM embed_cache ORDER BY updated_at ASC LIMIT ?",
                    (limit,),
                ).fetchall()
                for q_hash, dim, blob in rows_e:
                    self._embed_ram[str(q_hash)] = (int(dim), bytes(blob))
                    loaded["embed"] += 1
                self._evict_lru(self._embed_ram)

                rows_r = self._conn.execute(
                    "SELECT cache_key, settings_fp, chunks_json FROM retrieval_cache ORDER BY updated_at ASC LIMIT ?",
                    (limit,),
                ).fetchall()
                for ckey, fp, cjson in rows_r:
                    self._retrieval_ram[str(ckey)] = (str(fp), json.loads(cjson))
                    loaded["retrieval"] += 1
                self._evict_lru(self._retrieval_ram)

                rows_a = self._conn.execute(
                    "SELECT cache_key, settings_fp, kind, payload_json FROM answer_cache ORDER BY updated_at ASC LIMIT ?",
                    (limit,),
                ).fetchall()
                for ckey, fp, kind, pjson in rows_a:
                    self._answer_ram[str(ckey)] = (str(fp), str(kind), json.loads(pjson))
                    loaded["answer"] += 1
                self._evict_lru(self._answer_ram)
            except Exception as exc:
                logger.warning("Failed preloading cache from SQLite: %s", exc)
            return loaded

    # --- Layer 1: Query embeddings ---

    def get_embed(self, query: str) -> Optional[np.ndarray]:
        q_hash = _hash_text(query)
        with self._lock:
            hit = self._embed_ram.get(q_hash)
            if hit is not None:
                self._embed_ram.move_to_end(q_hash)
                self.metrics["embed"]["hits"] += 1
                dim, raw = hit
                return np.frombuffer(raw, dtype=np.float32, count=dim).copy()

            if self._conn is not None:
                try:
                    row = self._conn.execute(
                        "SELECT dim, vec FROM embed_cache WHERE q_hash = ?",
                        (q_hash,),
                    ).fetchone()
                    if row is not None:
                        dim, blob = int(row[0]), bytes(row[1])
                        self._embed_ram[q_hash] = (dim, blob)
                        self._evict_lru(self._embed_ram)
                        self.metrics["embed"]["hits"] += 1
                        return np.frombuffer(blob, dtype=np.float32, count=dim).copy()
                except Exception:
                    pass

            self.metrics["embed"]["misses"] += 1
            return None

    def put_embed(self, query: str, vec: np.ndarray) -> None:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        q_hash = _hash_text(query)
        blob = arr.tobytes()
        dim = int(arr.shape[0])
        now = time.time()
        with self._lock:
            self._embed_ram[q_hash] = (dim, blob)
            self._embed_ram.move_to_end(q_hash)
            self._evict_lru(self._embed_ram)
            if self._conn is not None:
                try:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO embed_cache(q_hash, dim, vec, updated_at) VALUES (?, ?, ?, ?)",
                        (q_hash, dim, blob, now),
                    )
                    self._conn.commit()
                except Exception:
                    pass

    # --- Layer 2: Retrieval chunks ---

    def get_retrieval(self, retrieval_fp: str, req_key: str) -> Optional[List[Dict[str, Any]]]:
        ckey = f"{retrieval_fp}:{req_key}"
        with self._lock:
            hit = self._retrieval_ram.get(ckey)
            if hit is not None:
                self._retrieval_ram.move_to_end(ckey)
                self.metrics["retrieval"]["hits"] += 1
                return copy.deepcopy(hit[1])

            if self._conn is not None:
                try:
                    row = self._conn.execute(
                        "SELECT chunks_json FROM retrieval_cache WHERE cache_key = ?",
                        (ckey,),
                    ).fetchone()
                    if row is not None:
                        chunks = json.loads(row[0])
                        self._retrieval_ram[ckey] = (retrieval_fp, chunks)
                        self._evict_lru(self._retrieval_ram)
                        self.metrics["retrieval"]["hits"] += 1
                        return copy.deepcopy(chunks)
                except Exception:
                    pass

            self.metrics["retrieval"]["misses"] += 1
            return None

    def put_retrieval(self, retrieval_fp: str, req_key: str, chunks: List[Dict[str, Any]]) -> None:
        ckey = f"{retrieval_fp}:{req_key}"
        stored = copy.deepcopy(chunks)
        now = time.time()
        with self._lock:
            self._retrieval_ram[ckey] = (retrieval_fp, stored)
            self._retrieval_ram.move_to_end(ckey)
            self._evict_lru(self._retrieval_ram)
            if self._conn is not None:
                try:
                    cjson = json.dumps(stored, ensure_ascii=False)
                    self._conn.execute(
                        "INSERT OR REPLACE INTO retrieval_cache(cache_key, settings_fp, req_key, chunks_json, updated_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (ckey, retrieval_fp, req_key, cjson, now),
                    )
                    self._conn.commit()
                except Exception:
                    pass

    # --- Layer 3: Final answers & chat replies ---

    def get_answer(self, answer_fp: str, kind: str, req_key: str) -> Optional[Dict[str, Any]]:
        ckey = f"{answer_fp}:{kind}:{req_key}"
        with self._lock:
            hit = self._answer_ram.get(ckey)
            if hit is not None:
                self._answer_ram.move_to_end(ckey)
                self.metrics["answer"]["hits"] += 1
                return copy.deepcopy(hit[2])

            if self._conn is not None:
                try:
                    row = self._conn.execute(
                        "SELECT payload_json FROM answer_cache WHERE cache_key = ?",
                        (ckey,),
                    ).fetchone()
                    if row is not None:
                        payload = json.loads(row[0])
                        self._answer_ram[ckey] = (answer_fp, kind, payload)
                        self._evict_lru(self._answer_ram)
                        self.metrics["answer"]["hits"] += 1
                        return copy.deepcopy(payload)
                except Exception:
                    pass

            self.metrics["answer"]["misses"] += 1
            return None

    def has_answer(self, answer_fp: str, kind: str, req_key: str) -> bool:
        """Check whether an answer entry exists without mutating hit/miss stats."""
        ckey = f"{answer_fp}:{kind}:{req_key}"
        with self._lock:
            if ckey in self._answer_ram:
                return True
            if self._conn is not None:
                try:
                    row = self._conn.execute(
                        "SELECT 1 FROM answer_cache WHERE cache_key = ?",
                        (ckey,),
                    ).fetchone()
                    return row is not None
                except Exception:
                    return False
            return False

    def put_answer(self, answer_fp: str, kind: str, req_key: str, payload: Dict[str, Any]) -> None:
        ckey = f"{answer_fp}:{kind}:{req_key}"
        stored = copy.deepcopy(payload)
        now = time.time()
        with self._lock:
            self._answer_ram[ckey] = (answer_fp, kind, stored)
            self._answer_ram.move_to_end(ckey)
            self._evict_lru(self._answer_ram)
            if self._conn is not None:
                try:
                    pjson = json.dumps(stored, ensure_ascii=False)
                    self._conn.execute(
                        "INSERT OR REPLACE INTO answer_cache(cache_key, settings_fp, kind, req_key, payload_json, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (ckey, answer_fp, kind, req_key, pjson, now),
                    )
                    self._conn.commit()
                except Exception:
                    pass

    # --- Management & Persistence ---

    def clear(self, scope: str = "current", retrieval_fp: str = "", answer_fp: str = "") -> Dict[str, int]:
        removed = {"embed": 0, "retrieval": 0, "answer": 0}
        sc = (scope or "current").strip().lower()
        with self._lock:
            if sc == "all":
                removed["embed"] = len(self._embed_ram)
                removed["retrieval"] = len(self._retrieval_ram)
                removed["answer"] = len(self._answer_ram)
                self._embed_ram.clear()
                self._retrieval_ram.clear()
                self._answer_ram.clear()
                if self._conn is not None:
                    for tbl, key in (("embed_cache", "embed"), ("retrieval_cache", "retrieval"), ("answer_cache", "answer")):
                        cur = self._conn.execute(f"DELETE FROM {tbl}")
                        removed[key] = max(removed[key], cur.rowcount if cur.rowcount >= 0 else 0)
                    self._conn.commit()
            elif sc == "current":
                r_keys = [k for k, (fp, _) in self._retrieval_ram.items() if fp == retrieval_fp]
                for k in r_keys:
                    del self._retrieval_ram[k]
                a_keys = [k for k, (fp, _, _) in self._answer_ram.items() if fp == answer_fp]
                for k in a_keys:
                    del self._answer_ram[k]
                removed["retrieval"] = len(r_keys)
                removed["answer"] = len(a_keys)
                if self._conn is not None:
                    cur_r = self._conn.execute("DELETE FROM retrieval_cache WHERE settings_fp = ?", (retrieval_fp,))
                    cur_a = self._conn.execute("DELETE FROM answer_cache WHERE settings_fp = ?", (answer_fp,))
                    removed["retrieval"] = max(removed["retrieval"], cur_r.rowcount if cur_r.rowcount >= 0 else 0)
                    removed["answer"] = max(removed["answer"], cur_a.rowcount if cur_a.rowcount >= 0 else 0)
                    self._conn.commit()
            elif sc == "answer":
                removed["answer"] = len(self._answer_ram)
                self._answer_ram.clear()
                if self._conn is not None:
                    cur = self._conn.execute("DELETE FROM answer_cache")
                    removed["answer"] = max(removed["answer"], cur.rowcount if cur.rowcount >= 0 else 0)
                    self._conn.commit()
            elif sc == "retrieval":
                removed["retrieval"] = len(self._retrieval_ram)
                removed["answer"] = len(self._answer_ram)
                self._retrieval_ram.clear()
                self._answer_ram.clear()
                if self._conn is not None:
                    cur_r = self._conn.execute("DELETE FROM retrieval_cache")
                    cur_a = self._conn.execute("DELETE FROM answer_cache")
                    removed["retrieval"] = max(removed["retrieval"], cur_r.rowcount if cur_r.rowcount >= 0 else 0)
                    removed["answer"] = max(removed["answer"], cur_a.rowcount if cur_a.rowcount >= 0 else 0)
                    self._conn.commit()
            elif sc == "embed":
                removed["embed"] = len(self._embed_ram)
                self._embed_ram.clear()
                if self._conn is not None:
                    cur = self._conn.execute("DELETE FROM embed_cache")
                    removed["embed"] = max(removed["embed"], cur.rowcount if cur.rowcount >= 0 else 0)
                    self._conn.commit()
            else:
                raise ValueError(f"Unknown cache clear scope: {scope}")
        return removed

    def stats(self, retrieval_fp: str = "", answer_fp: str = "") -> Dict[str, Any]:
        with self._lock:
            disk = {"embed": 0, "retrieval": 0, "answer": 0, "retrieval_active": 0, "answer_active": 0}
            if self._conn is not None:
                try:
                    disk["embed"] = int(self._conn.execute("SELECT COUNT(*) FROM embed_cache").fetchone()[0])
                    disk["retrieval"] = int(self._conn.execute("SELECT COUNT(*) FROM retrieval_cache").fetchone()[0])
                    disk["answer"] = int(self._conn.execute("SELECT COUNT(*) FROM answer_cache").fetchone()[0])
                    if retrieval_fp:
                        disk["retrieval_active"] = int(
                            self._conn.execute(
                                "SELECT COUNT(*) FROM retrieval_cache WHERE settings_fp = ?",
                                (retrieval_fp,),
                            ).fetchone()[0]
                        )
                    if answer_fp:
                        disk["answer_active"] = int(
                            self._conn.execute(
                                "SELECT COUNT(*) FROM answer_cache WHERE settings_fp = ?",
                                (answer_fp,),
                            ).fetchone()[0]
                        )
                except Exception:
                    pass

            ram_retrieval_active = sum(1 for fp, _ in self._retrieval_ram.values() if fp == retrieval_fp) if retrieval_fp else 0
            ram_answer_active = sum(1 for fp, _, _ in self._answer_ram.values() if fp == answer_fp) if answer_fp else 0

            return {
                "persist_enabled": self.persist_enabled,
                "db_path": str(self.db_path) if self.db_path is not None else None,
                "max_ram_items": self.max_ram_items,
                "layers": {
                    "embed": {
                        "ram": len(self._embed_ram),
                        "disk": disk["embed"],
                        "hits": self.metrics["embed"]["hits"],
                        "misses": self.metrics["embed"]["misses"],
                        "hit_rate": _hit_rate(self.metrics["embed"]["hits"], self.metrics["embed"]["misses"]),
                    },
                    "retrieval": {
                        "ram": len(self._retrieval_ram),
                        "ram_active": ram_retrieval_active,
                        "disk": disk["retrieval"],
                        "disk_active": disk["retrieval_active"],
                        "hits": self.metrics["retrieval"]["hits"],
                        "misses": self.metrics["retrieval"]["misses"],
                        "hit_rate": _hit_rate(self.metrics["retrieval"]["hits"], self.metrics["retrieval"]["misses"]),
                    },
                    "answer": {
                        "ram": len(self._answer_ram),
                        "ram_active": ram_answer_active,
                        "disk": disk["answer"],
                        "disk_active": disk["answer_active"],
                        "hits": self.metrics["answer"]["hits"],
                        "misses": self.metrics["answer"]["misses"],
                        "hit_rate": _hit_rate(self.metrics["answer"]["hits"], self.metrics["answer"]["misses"]),
                    },
                },
            }

    def save_runtime_settings(self, data: Dict[str, Any]) -> bool:
        if not self.persist_enabled or self.settings_path is None:
            return False
        try:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.settings_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.settings_path)
            return True
        except Exception as exc:
            logger.warning("Could not save runtime_settings.json: %s", exc)
            return False

    def load_runtime_settings(self) -> Optional[Dict[str, Any]]:
        if not self.persist_enabled or self.settings_path is None or not self.settings_path.exists():
            return None
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("Could not load runtime_settings.json: %s", exc)
            return None

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
