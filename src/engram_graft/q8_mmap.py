"""Zero-copy read-only mmap reader and IEEE-754 Q8_0 dequantizer for 200GB+ GGUF Engram tables."""

from __future__ import annotations

import mmap
import os
import pathlib
import struct

Q8_0_BLOCK_SIZE = 32
Q8_0_BLOCK_BYTES = 34  # 2-byte IEEE-754 FP16 delta + 32 signed int8 quants


def fp16_to_fp32(h: int) -> float:
    """Exact IEEE-754 half-precision uint16 to Python float."""
    raw = struct.pack("<H", h & 0xFFFF)
    return float(struct.unpack("<e", raw)[0])


def dequantize_q8_0_row(raw_row: bytes | memoryview, head_dim: int = 256) -> list[float]:
    """Dequantize one GGML Q8_0 row (e.g., 256 dims = 8 blocks = 272 bytes) into FP32."""
    if head_dim <= 0 or head_dim % Q8_0_BLOCK_SIZE != 0:
        raise ValueError(f"head_dim ({head_dim}) must be a positive multiple of {Q8_0_BLOCK_SIZE}")
    n_blocks = head_dim // Q8_0_BLOCK_SIZE
    expected = n_blocks * Q8_0_BLOCK_BYTES
    if len(raw_row) != expected:
        raise ValueError(f"Expected {expected} bytes for Q8_0 row, got {len(raw_row)}")

    mv = memoryview(raw_row)
    out = [0.0] * head_dim
    for b in range(n_blocks):
        base = b * Q8_0_BLOCK_BYTES
        (d,) = struct.unpack_from("<e", mv, base)
        qs = struct.unpack_from("<32b", mv, base + 2)
        out_base = b * Q8_0_BLOCK_SIZE
        for j in range(Q8_0_BLOCK_SIZE):
            out[out_base + j] = float(d) * float(qs[j])
    return out


def dequantize_q8_0_batch(raw_rows: object, head_dim: int = 256) -> object:
    """Vectorized NumPy Q8_0 dequantizer matching ``dequantize_q8_0_row`` bit-for-bit.

    ``raw_rows`` may be a 2D uint8 ndarray of shape ``(N, row_bytes)`` or contiguous bytes/buffer.
    Returns a ``float32`` ndarray of shape ``(N, head_dim)``.
    """
    import numpy as np

    if head_dim <= 0 or head_dim % Q8_0_BLOCK_SIZE != 0:
        raise ValueError(f"head_dim ({head_dim}) must be a positive multiple of {Q8_0_BLOCK_SIZE}")
    n_blocks = head_dim // Q8_0_BLOCK_SIZE
    row_bytes = n_blocks * Q8_0_BLOCK_BYTES
    arr = np.asarray(raw_rows, dtype=np.uint8)
    if arr.ndim == 1:
        if arr.size % row_bytes != 0:
            raise ValueError(f"Buffer size {arr.size} not divisible by row_bytes {row_bytes}")
        arr = arr.reshape(-1, row_bytes)
    if arr.ndim != 2 or arr.shape[1] != row_bytes:
        raise ValueError(f"Expected shape (N, {row_bytes}), got {arr.shape}")
    n = arr.shape[0]
    blocks = np.ascontiguousarray(arr).reshape(n, n_blocks, Q8_0_BLOCK_BYTES)
    scales = np.ascontiguousarray(blocks[:, :, :2]).view(np.float16).reshape(n, n_blocks, 1).astype(np.float32)
    quants = np.ascontiguousarray(blocks[:, :, 2:]).view(np.int8).astype(np.float32)
    return (scales * quants).reshape(n, head_dim)


class EngramMmapTable:
    """Cross-OS read-only mmap reader over a flat GGUF Q8_0 per_layer_token_embd tensor."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        data_offset: int,
        num_rows: int,
        head_dim: int = 256,
        cache_slots: int = 0,
    ) -> None:
        if head_dim <= 0 or head_dim % Q8_0_BLOCK_SIZE != 0:
            raise ValueError("Invalid head_dim for Q8_0 table")
        if cache_slots < 0 or (cache_slots > 0 and (cache_slots & (cache_slots - 1)) != 0):
            raise ValueError("cache_slots must be 0 or a power of two")
        self.path = pathlib.Path(path)
        self.data_offset = int(data_offset)
        self.num_rows = int(num_rows)
        self.head_dim = int(head_dim)
        self.row_bytes = (self.head_dim // Q8_0_BLOCK_SIZE) * Q8_0_BLOCK_BYTES
        self.cache_slots = int(cache_slots)
        self._cache_shift = 32 - (self.cache_slots.bit_length() - 1) if self.cache_slots > 0 else 0
        self._cache_tags: list[int] = [-1] * self.cache_slots
        self._cache_vals: list[list[float] | None] = [None] * self.cache_slots
        self.cache_hits = 0
        self.cache_misses = 0

        file_size = self.path.stat().st_size
        needed = self.data_offset + self.num_rows * self.row_bytes
        if file_size < needed:
            raise ValueError(f"File too small ({file_size} bytes) for {self.num_rows} rows (need {needed})")

        self._fh = self.path.open("rb")
        self._mm: mmap.mmap | None = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

    def _cache_index(self, row_id: int) -> int:
        return ((row_id * 2654435761) & 0xFFFFFFFF) >> self._cache_shift

    def get_row(self, row_id: int) -> list[float]:
        if self._mm is None:
            raise RuntimeError("EngramMmapTable is closed")
        if row_id < 0 or row_id >= self.num_rows:
            raise IndexError(f"row_id {row_id} out of range [0, {self.num_rows})")
        if self.cache_slots > 0:
            idx = self._cache_index(row_id)
            if self._cache_tags[idx] == row_id and self._cache_vals[idx] is not None:
                self.cache_hits += 1
                return list(self._cache_vals[idx])  # type: ignore[arg-type]
            self.cache_misses += 1
            start = self.data_offset + row_id * self.row_bytes
            vals = dequantize_q8_0_row(self._mm[start : start + self.row_bytes], head_dim=self.head_dim)
            self._cache_tags[idx] = row_id
            self._cache_vals[idx] = vals
            return list(vals)
        start = self.data_offset + row_id * self.row_bytes
        raw = self._mm[start : start + self.row_bytes]
        return dequantize_q8_0_row(raw, head_dim=self.head_dim)

    def gather_concat(self, row_ids: list[int]) -> list[float]:
        out: list[float] = []
        for rid in row_ids:
            out.extend(self.get_row(rid))
        return out

    def fetch_rows_batch(self, row_ids: object) -> object:
        """Vectorized NumPy batch Q8_0 dequantization over flat row IDs.

        Accepts a 1D/ND integer array-like of row IDs; negative IDs produce zero rows.
        Returns a ``float32`` ``np.ndarray`` of shape ``(*row_ids.shape, head_dim)``.
        """
        import numpy as np

        if self._mm is None:
            raise RuntimeError("EngramMmapTable is closed")
        ids = np.asarray(row_ids, dtype=np.int64)
        orig_shape = ids.shape
        flat = ids.reshape(-1)
        n = flat.shape[0]
        n_blocks = self.head_dim // Q8_0_BLOCK_SIZE
        raw_buf = np.empty((n, self.row_bytes), dtype=np.uint8)
        valid_mask = (flat >= 0) & (flat < self.num_rows)
        valid_indices = np.nonzero(valid_mask)[0]
        mm_arr = np.frombuffer(self._mm, dtype=np.uint8, count=self.data_offset + self.num_rows * self.row_bytes)
        if valid_indices.size > 0:
            v_ids = flat[valid_indices]
            starts = self.data_offset + v_ids * self.row_bytes
            for out_i, st in zip(valid_indices.tolist(), starts.tolist()):
                raw_buf[out_i] = mm_arr[st : st + self.row_bytes]
        out = dequantize_q8_0_batch(raw_buf, head_dim=self.head_dim)
        if valid_indices.size < n:
            out[~valid_mask] = 0.0
        return out.reshape(*orig_shape, self.head_dim)

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> EngramMmapTable:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
