"""Extract DeepSeek-V4.1-Flash-1214 pretrained Engram wkv (L1, L14), q/k weights, embed, head, and norm
directly via HTTP byte-range requests from HuggingFace safetensors shards.

Also computes closed-form shared-vocabulary ridge alignment matrices W_align_lex / W_align_embed / W_align_head
mapping DeepSeek-V4.1 (d=5120) -> recipient model (e.g. Qwen3.5-4B, d=2560).

Strictly Volta-safe: converts BF16/FP8 on CPU in FP32 and saves clean FP16/FP32 .npy/.pt files.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from engram_graft.hash_bridge import match_shared_vocabulary

HF_BASE = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main"
HEADERS_BASE = {"User-Agent": "nemosand-extractor/1.0"}


def fetch_range(url: str, start: int, end_inclusive: int, *, chunk_size: int = 8 * 1024 * 1024, retries: int = 5) -> bytes:
    """Download exact HTTP byte range [start, end_inclusive] with retries and chunking."""
    total = end_inclusive - start + 1
    out = bytearray()
    pos = start
    while pos <= end_inclusive:
        chunk_end = min(end_inclusive, pos + chunk_size - 1)
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                hdrs = dict(HEADERS_BASE)
                hdrs["Range"] = f"bytes={pos}-{chunk_end}"
                req = urllib.request.Request(url, headers=hdrs)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    status = getattr(resp, "status", 200)
                    if status not in (200, 206):
                        raise RuntimeError(f"Unexpected HTTP status {status}")
                    data = resp.read()
                expected = chunk_end - pos + 1
                if len(data) != expected:
                    raise RuntimeError(f"Short read: got {len(data)} bytes, expected {expected}")
                out.extend(data)
                pos = chunk_end + 1
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(min(15.0, 2.0 ** attempt))
        if last_err is not None:
            raise RuntimeError(f"Failed range {pos}-{chunk_end} from {url}: {last_err}") from last_err
    assert len(out) == total
    return bytes(out)


def fetch_safetensors_header(shard_name: str) -> tuple[int, dict]:
    url = f"{HF_BASE}/{shard_name}"
    raw = fetch_range(url, 0, 16383, chunk_size=16384)
    hlen = struct.unpack("<Q", raw[:8])[0]
    if 8 + hlen > len(raw):
        raw = fetch_range(url, 0, 8 + hlen - 1, chunk_size=8 + hlen)
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    return 8 + hlen, hdr


def fetch_tensor_bytes(shard_name: str, data_base: int, entry: dict) -> bytes:
    url = f"{HF_BASE}/{shard_name}"
    s, e = entry["data_offsets"]
    return fetch_range(url, data_base + s, data_base + e - 1)


def decode_bf16_to_f32(raw: bytes, shape: list[int]) -> torch.Tensor:
    t_u16 = torch.frombuffer(bytearray(raw), dtype=torch.uint16).reshape(shape)
    return t_u16.view(torch.bfloat16).to(torch.float32).contiguous()


def decode_f8_e8m0_to_f32(raw: bytes, shape: list[int]) -> torch.Tensor:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
    assert not np.any(b == 255), "Encountered NaN sentinel 255 in E8M0 scale tensor"
    # IEEE 754 float32 bits for 2^(b - 127)
    exp_bits = (b.astype(np.uint32) << 23)
    # b == 0 -> 2^-127 is subnormal float32: 0x00400000
    f32 = exp_bits.view(np.float32)
    f32 = np.where(b == 0, np.float32(2.0 ** -127), f32)
    return torch.from_numpy(f32.copy())


def dequant_wkv_fp8(raw_w: bytes, shape_w: list[int], raw_s: bytes, shape_s: list[int], block_size: int = 32) -> torch.Tensor:
    w_u8 = torch.frombuffer(bytearray(raw_w), dtype=torch.uint8).reshape(shape_w)
    w_fp8 = w_u8.view(torch.float8_e4m3fn)
    w_f32 = w_fp8.to(torch.float32)
    s_f32 = decode_f8_e8m0_to_f32(raw_s, shape_s)
    s_exp = s_f32.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    assert s_exp.shape == w_f32.shape, f"Shape mismatch: {s_exp.shape} vs {w_f32.shape}"
    out = w_f32 * s_exp
    assert torch.isfinite(out).all(), "Non-finite value after FP8 wkv dequantization"
    return out


def rms_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def topk_retrieval(pred: torch.Tensor, target: torch.Tensor, k_list: tuple[int, ...] = (1, 5)) -> dict[str, float]:
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    m = p.shape[0]
    hits = {k: 0 for k in k_list}
    for i in range(0, m, 1024):
        sim = p[i : i + 1024] @ t.T
        gt = torch.arange(i, min(i + 1024, m), device=p.device).unsqueeze(1)
        topk = sim.topk(max(k_list), dim=-1).indices
        for k in k_list:
            hits[k] += int((topk[:, :k] == gt).any(dim=-1).sum().item())
    return {f"top{k}": round(hits[k] / max(1, m), 4) for k in k_list}


def tokenizer_pieces(tok) -> list[tuple[int, bytes, bool]]:
    special = set(getattr(tok, "all_special_ids", []) or [])
    vocab_size = len(tok)
    pieces: list[tuple[int, bytes, bool]] = []
    for tid in range(vocab_size):
        is_ctrl = tid in special
        if is_ctrl:
            pieces.append((tid, b"", True))
            continue
        try:
            s = tok.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            pieces.append((tid, s.encode("utf-8", errors="ignore"), False))
        except Exception:
            pieces.append((tid, b"", True))
    return pieces


def tensor_stats(name: str, t: torch.Tensor) -> dict:
    tf = t.float()
    return {
        "name": name,
        "shape": list(tf.shape),
        "rms": round(float(tf.pow(2).mean().sqrt().item()), 6),
        "mean": round(float(tf.mean().item()), 6),
        "min": round(float(tf.min().item()), 6),
        "max": round(float(tf.max().item()), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--summary-json", required=True)
    ap.add_argument("--recipient-model-dir", default="")
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--skip-download-if-exists", action="store_true")
    ap.add_argument("--ridge-lam", type=float, default=1e-3)
    ap.add_argument("--w-embed", type=float, default=0.35)
    ap.add_argument("--w-head", type=float, default=0.65)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = pathlib.Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    stats: dict[str, dict] = {}

    # 1. Extract Layer 1 & Layer 14 Engram wkv + q_weight + k_weight
    engram_shards = [
        (1, "l1", "model-00047-of-00048.safetensors"),
        (14, "l14", "model-00048-of-00048.safetensors"),
    ]
    for lid, tag, shard in engram_shards:
        wk_p = out_dir / f"{tag}_w_k_f16.npy"
        wv_p = out_dir / f"{tag}_w_v_f16.npy"
        qk_p = out_dir / f"{tag}_qk_weight_f32.npy"
        if args.skip_download_if_exists and wk_p.exists() and wv_p.exists() and qk_p.exists():
            print(f"[{tag}] Skipping download, files exist.", flush=True)
            continue
        print(f"[{tag}] Fetching header for {shard} ...", flush=True)
        base, hdr = fetch_safetensors_header(shard)
        qw_e = hdr[f"layers.{lid}.engram.q_weight"]
        kw_e = hdr[f"layers.{lid}.engram.k_weight"]
        wkv_w_e = hdr[f"layers.{lid}.engram.wkv.weight"]
        wkv_s_e = hdr[f"layers.{lid}.engram.wkv.scale"]

        print(f"[{tag}] Downloading q/k weights + wkv FP8 ({(wkv_w_e['data_offsets'][1]-wkv_w_e['data_offsets'][0])/1e6:.2f} MB) ...", flush=True)
        qw = decode_bf16_to_f32(fetch_tensor_bytes(shard, base, qw_e), qw_e["shape"])
        kw = decode_bf16_to_f32(fetch_tensor_bytes(shard, base, kw_e), kw_e["shape"])
        raw_w = fetch_tensor_bytes(shard, base, wkv_w_e)
        raw_s = fetch_tensor_bytes(shard, base, wkv_s_e)
        wkv = dequant_wkv_fp8(raw_w, wkv_w_e["shape"], raw_s, wkv_s_e["shape"], block_size=32)

        assert wkv.shape == (25600, 6144), f"Unexpected wkv shape: {wkv.shape}"
        w_k = wkv[:20480].reshape(4, 5120, 6144)
        w_v = wkv[20480:]
        qk = qw * kw

        stats[f"{tag}_w_k"] = tensor_stats(f"{tag}_w_k", w_k)
        stats[f"{tag}_w_v"] = tensor_stats(f"{tag}_w_v", w_v)
        stats[f"{tag}_qk_weight"] = tensor_stats(f"{tag}_qk_weight", qk)
        print(f"[{tag}] Stats: {stats[f'{tag}_w_k']} | {stats[f'{tag}_w_v']} | {stats[f'{tag}_qk_weight']}", flush=True)

        np.save(wk_p, w_k.to(torch.float16).numpy())
        np.save(wv_p, w_v.to(torch.float16).numpy())
        np.save(qk_p, qk.to(torch.float32).numpy())
        del wkv, w_k, w_v, qk, qw, kw, raw_w, raw_s

    # 2. Extract embed, head, norm
    emb_p = out_dir / "ds41_embed_f16.npy"
    if not (args.skip_download_if_exists and emb_p.exists()):
        shard = "model-00002-of-00048.safetensors"
        print(f"[embed] Fetching {shard} ...", flush=True)
        base, hdr = fetch_safetensors_header(shard)
        e = hdr["embed.weight"]
        emb = decode_bf16_to_f32(fetch_tensor_bytes(shard, base, e), e["shape"])
        assert torch.isfinite(emb).all()
        stats["ds41_embed"] = tensor_stats("ds41_embed", emb)
        print(f"[embed] Stats: {stats['ds41_embed']}", flush=True)
        np.save(emb_p, emb.to(torch.float16).numpy())
        del emb

    head_p = out_dir / "ds41_head_f16.npy"
    norm_p = out_dir / "ds41_norm_f32.npy"
    if not (args.skip_download_if_exists and head_p.exists() and norm_p.exists()):
        shard = "model-00043-of-00048.safetensors"
        print(f"[head] Fetching {shard} ...", flush=True)
        base, hdr = fetch_safetensors_header(shard)
        he = hdr["head.weight"]
        ne = hdr["norm.weight"]
        head = decode_bf16_to_f32(fetch_tensor_bytes(shard, base, he), he["shape"])
        norm = decode_bf16_to_f32(fetch_tensor_bytes(shard, base, ne), ne["shape"])
        assert torch.isfinite(head).all() and torch.isfinite(norm).all()
        stats["ds41_head"] = tensor_stats("ds41_head", head)
        stats["ds41_norm"] = tensor_stats("ds41_norm", norm)
        print(f"[head] Stats: {stats['ds41_head']} | {stats['ds41_norm']}", flush=True)
        np.save(head_p, head.to(torch.float16).numpy())
        np.save(norm_p, norm.to(torch.float32).numpy())
        del head, norm

    # 3. Compute shared-vocabulary ridge alignment if recipient model dir given
    align_summary: dict = {}
    if args.recipient_model_dir:
        print(f"[align] Matching shared vocabulary with {args.recipient_model_dir} ...", flush=True)
        don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
        rec_tok = AutoTokenizer.from_pretrained(args.recipient_model_dir, trust_remote_code=True)
        don_pieces = tokenizer_pieces(don_tok)
        rec_pieces = tokenizer_pieces(rec_tok)
        pairs = match_shared_vocabulary(don_pieces, rec_pieces)
        n_shared = len(pairs)
        print(f"[align] Shared exact byte-piece tokens: {n_shared}", flush=True)
        don_ids = np.array([p[0] for p in pairs], dtype=np.int64)
        rec_ids = np.array([p[1] for p in pairs], dtype=np.int64)

        ds_emb_all = np.load(emb_p)
        ds_head_all = np.load(head_p)
        rec_model = AutoModelForCausalLM.from_pretrained(args.recipient_model_dir, dtype=torch.float16, trust_remote_code=True)
        rec_emb_all = rec_model.get_input_embeddings().weight.detach().float().cpu()
        rec_head_all = rec_model.get_output_embeddings().weight.detach().float().cpu()
        del rec_model

        ds_e = torch.from_numpy(ds_emb_all[don_ids].astype(np.float32))
        ds_o = torch.from_numpy(ds_head_all[don_ids].astype(np.float32))
        rec_e = rec_emb_all[rec_ids]
        rec_o = rec_head_all[rec_ids]
        del ds_emb_all, ds_head_all, rec_emb_all, rec_head_all

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        rng = np.random.default_rng(2026)
        perm = rng.permutation(n_shared)
        nv = n_shared // 10
        iv, it = perm[:nv], perm[nv:]

        de_tr = rms_norm_f32(ds_e[it]).to(device)
        do_tr = rms_norm_f32(ds_o[it]).to(device)
        re_tr = rms_norm_f32(rec_e[it]).to(device)
        ro_tr = rms_norm_f32(rec_o[it]).to(device)

        de_va = rms_norm_f32(ds_e[iv]).to(device)
        do_va = rms_norm_f32(ds_o[iv]).to(device)
        re_va = rms_norm_f32(rec_e[iv]).to(device)
        ro_va = rms_norm_f32(rec_o[iv]).to(device)

        d_ds = de_tr.shape[1]
        eye = torch.eye(d_ds, device=device, dtype=torch.float32)
        xtx_e = (de_tr.T @ de_tr) / de_tr.shape[0]
        xty_e = (de_tr.T @ re_tr) / de_tr.shape[0]
        xtx_o = (do_tr.T @ do_tr) / do_tr.shape[0]
        xty_o = (do_tr.T @ ro_tr) / do_tr.shape[0]

        lam = args.ridge_lam
        w_align_lex = torch.linalg.solve(
            args.w_embed * xtx_e + args.w_head * xtx_o + lam * eye,
            args.w_embed * xty_e + args.w_head * xty_o,
        )
        w_align_embed = torch.linalg.solve(xtx_e + lam * eye, xty_e)
        w_align_head = torch.linalg.solve(xtx_o + lam * eye, xty_o)

        eval_m = min(2048, de_va.shape[0])
        align_summary = {
            "n_shared": n_shared,
            "n_train": int(len(it)),
            "n_val": int(len(iv)),
            "ridge_lam": lam,
            "w_embed": args.w_embed,
            "w_head": args.w_head,
            "lex_ret_e": topk_retrieval(de_va[:eval_m] @ w_align_lex, re_va[:eval_m]),
            "lex_ret_o": topk_retrieval(do_va[:eval_m] @ w_align_lex, ro_va[:eval_m]),
            "embed_only_ret_e": topk_retrieval(de_va[:eval_m] @ w_align_embed, re_va[:eval_m]),
            "head_only_ret_o": topk_retrieval(do_va[:eval_m] @ w_align_head, ro_va[:eval_m]),
        }
        print(f"[align] Summary: {json.dumps(align_summary)}", flush=True)

        torch.save(
            {
                "W_align_lex": w_align_lex.cpu(),
                "W_align_embed": w_align_embed.cpu(),
                "W_align_head": w_align_head.cpu(),
                "summary": align_summary,
            },
            out_dir / "W_align_lex.pt",
        )

    summary = {
        "out_dir": str(out_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "stats": stats,
        "alignment": align_summary,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] Saved summary to {summary_path} in {summary['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
