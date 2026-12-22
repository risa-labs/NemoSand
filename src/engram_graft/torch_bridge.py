"""Cross-tokenizer UTF-8 byte-span bridge producing DeepSeek-V4.1 Slot 0 & Slot 1 row IDs.

Reads metadata dynamically from ``ds41_engram_meta.json`` and canonical mapping from
``ds41_token_map.bin`` (never hardcoding dimensions or primes).
"""

from __future__ import annotations

import json
import pathlib
import struct
from collections.abc import Sequence

import numpy as np

from engram_graft.hash_bridge import CausalCrossTokenizerBridge, compute_engram_row_ids


def load_ds41_engram_meta(meta_json_path: str | pathlib.Path) -> dict:
    return json.loads(pathlib.Path(meta_json_path).read_text(encoding="utf-8"))


def load_token_map_bin(token_map_bin_path: str | pathlib.Path) -> list[int]:
    raw = pathlib.Path(token_map_bin_path).read_bytes()
    if len(raw) == 0 or len(raw) % 8 != 0:
        raise ValueError(f"Invalid ds41_token_map.bin length: {len(raw)}")
    n = len(raw) // 8
    return list(struct.unpack(f"<{n}q", raw))


class DS41CrossTokenizerBridge:
    """Maps recipient token ID sequences to DeepSeek-V4.1 Slot 0 (blk.1) and Slot 1 (blk.14) row IDs."""

    def __init__(
        self,
        *,
        recipient_tokenizer: object,
        donor_tokenizer: object,
        meta_json_path: str | pathlib.Path,
        token_map_bin_path: str | pathlib.Path,
        window_tokens: int = 8,
    ) -> None:
        self.meta = load_ds41_engram_meta(meta_json_path)
        self.token_map = load_token_map_bin(token_map_bin_path)
        self.ngram_size = int(self.meta["ngram_size"])
        self.heads_per_ngram = int(self.meta["heads_per_ngram"])
        self.n_cols = int(self.meta["n_cols_per_layer"])
        self.head_dim = int(self.meta["ple_head_dim"])
        self.pad_mapped = int(self.meta.get("engram_pad_mapped_id", 2))
        self.mult = [int(x) for x in self.meta["layer_multipliers_u64"]]
        self.head_offsets = [int(x) for x in self.meta["head_offsets"]]
        self.head_primes = [int(x) for x in self.meta["head_vocab_sizes"]]
        self.recipient_tokenizer = recipient_tokenizer
        self.donor_tokenizer = donor_tokenizer

        special_ids = set(getattr(recipient_tokenizer, "all_special_ids", []) or [])
        piece_cache: dict[int, bytes] = {}

        def decode_piece(tid: int) -> bytes:
            cached = piece_cache.get(tid)
            if cached is not None:
                return cached
            txt = recipient_tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            raw = txt.encode("utf-8", errors="ignore")
            piece_cache[tid] = raw
            return raw

        def is_control(tid: int) -> bool:
            return tid < 0 or tid in special_ids

        def donor_encode(raw: bytes) -> Sequence[int]:
            s = raw.decode("utf-8", errors="ignore")
            if not s:
                return []
            return donor_tokenizer.encode(s, add_special_tokens=False)

        self._bridge = CausalCrossTokenizerBridge(
            recipient_decode_piece=decode_piece,
            recipient_is_control=is_control,
            donor_encode_utf8=donor_encode,
            window_tokens=window_tokens,
            think_bridge_mode=0,
        )

    def hash_sequence(
        self,
        token_ids: Sequence[int],
        *,
        slot: int,
        shuffled: bool = False,
        shuffle_seed: int = 42,
    ) -> np.ndarray:
        """Return int64 array of shape ``(T, n_cols)`` with ``-1`` on dead/control tokens."""
        t_len = len(token_ids)
        out = np.full((t_len, self.n_cols), -1, dtype=np.int64)
        m_slice = self.mult[slot * self.ngram_size : (slot + 1) * self.ngram_size]
        o_slice = self.head_offsets[slot * self.n_cols : (slot + 1) * self.n_cols]
        p_slice = self.head_primes[slot * self.n_cols : (slot + 1) * self.n_cols]

        for pos in range(t_len):
            is_dead, ds_ids = self._bridge.donor_suffix_ids(token_ids, pos)
            if is_dead or not ds_ids:
                continue
            rids = compute_engram_row_ids(
                ds_ids,
                token_map=self.token_map,
                pad_mapped=self.pad_mapped,
                multipliers=m_slice,
                head_offsets=o_slice,
                head_primes=p_slice,
                ngram_size=self.ngram_size,
                heads_per_ngram=self.heads_per_ngram,
                shuffled=shuffled,
                shuffle_seed=shuffle_seed,
                slot=slot,
            )
            out[pos] = np.asarray(rids, dtype=np.int64)
        return out
