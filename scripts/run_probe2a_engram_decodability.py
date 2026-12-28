"""Probe 2A: Three-Way Mechanistic Fact Decodability Directly from DeepSeek-V4.1 Engram Rows.

Separates three scientific outcomes without DS4.1's 285 GiB MoE experts in the loop:
  1. Linearly decodable attributes: Linear probe on donor Engram beats sham + Qwen3.5-4B on unseen entities.
  2. Nonlinearly tangled codebook (A1.5): 2-layer FiLM MLP beats sham + Qwen3.5-4B while linear lags/fails.
  3. Opaque MoE routing key (A2): Neither linear nor MLP beats sham + Qwen3.5-4B on unseen entities.

Avoids flat open-vocabulary false-negative traps via two complementary entity-disjoint tracks on PopQA (14,267 rows):
  - Track A (Closed / recurring-answer relations: occupation, country, genre, sport, religion):
      Per-relation L2 logistic regression vs 2-layer FiLM MLP -> Top-1 / Top-5 accuracy & NLL.
  - Track B (ALL 16 relations including director, author, composer, capital, place of birth, ...):
      Continuous answer-embedding regression & within-relation contrastive retrieval into BOTH
      DS4.1 (5120-d) and Qwen3.5-4B (2560-d) answer embeddings -> exact dual Ridge vs 2-layer FiLM InfoNCE MLP
      -> within-relation R@1, R@5, R@10, MRR, and within-relation cosine margin.

Evaluates ALL donor representations (e_L1, e_L14, e_L1+e_L14 last/span, v_L1, v_L14, v_L1+v_L14, k_L1+k_L14, kv)
against matched SplitMix64 sham controls, frozen Qwen3.5-4B entity & question-end hidden states, and net headroom
combos (Qwen + donor), with dedicated spotlight slices on Control 2's exact PopQA wins (75 total, 43 d3-8, 33 L14).
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import pathlib
import random
import re
import string
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

from engram_graft.hash_bridge import compute_engram_row_ids
from engram_graft.q8_mmap import EngramMmapTable
from engram_graft.torch_bridge import load_ds41_engram_meta, load_token_map_bin

CLOSED_RELATIONS = ("occupation", "country", "genre", "sport", "religion")


def norm_str(s: str | None) -> str:
    if not s:
        return ""
    s = str(s).lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def parse_possible_answers(raw) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        v = json.loads(raw)
        if isinstance(v, list):
            return [str(x) for x in v if str(x).strip()]
    except Exception:
        pass
    try:
        v = ast.literal_eval(raw)
        if isinstance(v, list):
            return [str(x) for x in v if str(x).strip()]
    except Exception:
        pass
    return [raw]


def fetch_rows_fast(table: EngramMmapTable, row_ids: np.ndarray) -> np.ndarray:
    """Fast deduplicated batch Q8_0 fetch via np.unique (avoids redundant mmap reads)."""
    orig_shape = row_ids.shape
    flat = row_ids.reshape(-1)
    uniq, inv = np.unique(flat, return_inverse=True)
    uniq_vals = table.fetch_rows_batch(uniq)  # [U, head_dim] float32
    return uniq_vals[inv].reshape(*orig_shape, table.head_dim)


def find_entity_token_span(tok, question: str, subj: str) -> tuple[list[int], list[int], bool]:
    """Return (token_ids, entity_token_indices, exact_char_match) using fast tokenizer offsets or subseq fallback."""
    try:
        enc = tok(question, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
    except Exception:
        ids = tok.encode(question, add_special_tokens=False)
        offsets = None
    if not ids:
        return [0], [0], False

    if offsets is not None:
        q_low = question.lower()
        s_low = subj.lower().strip()
        idx = q_low.find(s_low)
        if idx >= 0 and s_low:
            end = idx + len(s_low)
            span = [i for i, (a, b) in enumerate(offsets) if b > idx and a < end]
            if span:
                return ids, span, True
        words = [w for w in re.split(r"\s+", s_low) if len(w) >= 3]
        for w in sorted(words, key=len, reverse=True):
            idx = q_low.find(w)
            if idx >= 0:
                end = idx + len(w)
                span = [i for i, (a, b) in enumerate(offsets) if b > idx and a < end]
                if span:
                    return ids, span, False
    else:
        for cand in (" " + subj.strip(), subj.strip()):
            sub = tok.encode(cand, add_special_tokens=False)
            if sub:
                for i in range(len(ids) - len(sub) + 1):
                    if ids[i : i + len(sub)] == sub:
                        return ids, list(range(i, i + len(sub))), True

    return ids, [max(0, len(ids) - 2)], False


def compute_entity_slot_rows(
    don_ids: list[int],
    span: list[int],
    *,
    token_map: list[int],
    pad_mapped: int,
    meta: dict,
    slot: int,
    shuffled: bool = False,
    shuffle_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact DS4.1 native n-gram row IDs at entity last token and full entity span."""
    ng = int(meta["ngram_size"])
    hpn = int(meta["heads_per_ngram"])
    n_cols = int(meta["n_cols_per_layer"])
    mults = [int(x) for x in meta["layer_multipliers_u64"][slot * ng : (slot + 1) * ng]]
    offs = [int(x) for x in meta["head_offsets"][slot * n_cols : (slot + 1) * n_cols]]
    primes = [int(x) for x in meta["head_vocab_sizes"][slot * n_cols : (slot + 1) * n_cols]]

    span_rows = []
    for pos in span:
        r = compute_engram_row_ids(
            don_ids[: pos + 1],
            token_map=token_map,
            pad_mapped=pad_mapped,
            multipliers=mults,
            head_offsets=offs,
            head_primes=primes,
            ngram_size=ng,
            heads_per_ngram=hpn,
            shuffled=shuffled,
            shuffle_seed=shuffle_seed,
            slot=slot,
        )
        span_rows.append(r)
    arr = np.asarray(span_rows, dtype=np.int64)  # [S, 24]
    return arr[-1], arr  # last [24], all_span [S, 24]


def standardize_on_train(x: torch.Tensor, tr_idx: np.ndarray) -> torch.Tensor:
    """Zero-mean, unit-RMS standardization fitted strictly on tr_idx."""
    xf = x.float()
    mu = xf[tr_idx].mean(dim=0, keepdim=True)
    xc = xf - mu
    rms = xc[tr_idx].pow(2).mean(dim=-1, keepdim=True).sqrt().mean().clamp(min=1e-6)
    return xc / rms


# =============================================================================
# Track A: Closed-Class Classification (Per-Relation Linear vs 2-Layer FiLM MLP)
# =============================================================================
class FiLMClosedMLP(nn.Module):
    def __init__(self, d_in: int, n_rels: int, rel_n_classes: list[int], hidden: int = 1024, drop: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.rel_gamma = nn.Embedding(n_rels, hidden)
        self.rel_beta = nn.Embedding(n_rels, hidden)
        nn.init.ones_(self.rel_gamma.weight)
        nn.init.zeros_(self.rel_beta.weight)
        self.fc2 = nn.Linear(hidden, 512)
        self.ln2 = nn.LayerNorm(512)
        self.drop = nn.Dropout(drop)
        self.heads = nn.ModuleList([nn.Linear(512, nc) for nc in rel_n_classes])

    def forward_rel(self, x: torch.Tensor, rel_id: int) -> torch.Tensor:
        h = self.drop(F.gelu(self.ln1(self.fc1(x))))
        g = self.rel_gamma.weight[rel_id].unsqueeze(0)
        b = self.rel_beta.weight[rel_id].unsqueeze(0)
        h = self.drop(F.gelu(self.ln2(self.fc2(h * g + b))))
        return self.heads[rel_id](h)


def eval_closed_linear(
    x_all: torch.Tensor,
    rels: np.ndarray,
    y_cls: np.ndarray,
    alias_sets: list[set[int]],
    tr_idx: np.ndarray,
    dv_idx: np.ndarray,
    te_idx: np.ndarray,
    rel_n_classes: list[int],
    device: torch.device,
) -> dict:
    """Per-relation L2 multinomial logistic regression with wd tuned on entity-disjoint dev."""
    x_std = standardize_on_train(x_all, tr_idx).to(device)
    d_in = x_std.size(1)
    n_rels = len(rel_n_classes)

    te_top1 = np.zeros(len(te_idx), dtype=np.int64)
    te_top5 = np.zeros(len(te_idx), dtype=np.int64)
    te_nll = np.zeros(len(te_idx), dtype=np.float64)
    per_rel_acc = {}

    for r in range(n_rels):
        nc = rel_n_classes[r]
        tr_r = tr_idx[rels[tr_idx] == r]
        dv_r = dv_idx[rels[dv_idx] == r]
        te_mask = np.nonzero(rels[te_idx] == r)[0]
        te_r = te_idx[te_mask]

        xr_tr, yr_tr = x_std[tr_r], torch.tensor(y_cls[tr_r], dtype=torch.long, device=device)
        xr_dv, yr_dv = x_std[dv_r], torch.tensor(y_cls[dv_r], dtype=torch.long, device=device)
        xr_te, yr_te = x_std[te_r], torch.tensor(y_cls[te_r], dtype=torch.long, device=device)

        best_loss = float("inf")
        best_state = None
        for wd in (1e-3, 1e-2, 1e-1, 1.0, 5.0):
            clf = nn.Linear(d_in, nc).to(device)
            opt = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=wd)
            best_wd_dv = float("inf")
            best_wd_st = None
            for ep in range(80):
                clf.train()
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(clf(xr_tr), yr_tr)
                loss.backward()
                opt.step()
                if (ep + 1) % 5 == 0:
                    clf.eval()
                    with torch.no_grad():
                        dv_l = float(F.cross_entropy(clf(xr_dv), yr_dv).item())
                    if dv_l < best_wd_dv:
                        best_wd_dv = dv_l
                        best_wd_st = {k: v.detach().clone() for k, v in clf.state_dict().items()}
            if best_wd_dv < best_loss:
                best_loss = best_wd_dv
                best_state = best_wd_st

        clf = nn.Linear(d_in, nc).to(device)
        clf.load_state_dict(best_state)
        clf.eval()
        with torch.no_grad():
            lg = clf(xr_te)
            lps = F.log_softmax(lg, dim=-1)
            nll_r = -lps[torch.arange(len(te_r), device=device), yr_te].cpu().numpy()
            top5_r = lg.topk(min(5, nc), dim=-1).indices.cpu().numpy()

        hits1 = []
        for j, ti in enumerate(te_mask):
            g_idx = te_idx[ti]
            valid = alias_sets[g_idx]
            h1 = int(int(top5_r[j, 0]) in valid)
            h5 = int(any(int(c) in valid for c in top5_r[j]))
            te_top1[ti] = h1
            te_top5[ti] = h5
            te_nll[ti] = float(nll_r[j])
            hits1.append(h1)
        per_rel_acc[CLOSED_RELATIONS[r]] = round(float(np.mean(hits1)), 4)

    return {
        "top1": round(float(te_top1.mean()), 4),
        "top5": round(float(te_top5.mean()), 4),
        "nll": round(float(te_nll.mean()), 4),
        "per_rel_top1": per_rel_acc,
        "item_top1": te_top1,
        "item_nll": te_nll,
    }


def eval_closed_mlp(
    x_all: torch.Tensor,
    rels: np.ndarray,
    y_cls: np.ndarray,
    alias_sets: list[set[int]],
    tr_idx: np.ndarray,
    dv_idx: np.ndarray,
    te_idx: np.ndarray,
    rel_n_classes: list[int],
    device: torch.device,
    seed: int = 42,
) -> dict:
    """Shared 2-layer FiLM nonlinear MLP across the 5 closed relations, early-stopped on dev."""
    torch.manual_seed(seed)
    x_std = standardize_on_train(x_all, tr_idx).to(device)
    d_in = x_std.size(1)
    n_rels = len(rel_n_classes)

    best_dv = float("inf")
    best_state = None
    for wd in (1e-2, 1e-1, 5e-1):
        torch.manual_seed(seed)
        mlp = FiLMClosedMLP(d_in, n_rels, rel_n_classes, hidden=1024, drop=0.3).to(device)
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        for ep in range(60):
            mlp.train()
            perm = np.random.RandomState(seed + ep).permutation(tr_idx)
            for b0 in range(0, len(perm), 256):
                bi = perm[b0 : b0 + 256]
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                cnt = 0
                for r in range(n_rels):
                    m = bi[rels[bi] == r]
                    if len(m) == 0:
                        continue
                    lg = mlp.forward_rel(x_std[m], r)
                    yt = torch.tensor(y_cls[m], dtype=torch.long, device=device)
                    loss_sum = loss_sum + F.cross_entropy(lg, yt, reduction="sum")
                    cnt += len(m)
                (loss_sum / max(1, cnt)).backward()
                opt.step()
            sched.step()
            if (ep + 1) % 3 == 0:
                mlp.eval()
                with torch.no_grad():
                    dv_sum = 0.0
                    dv_cnt = 0
                    for r in range(n_rels):
                        m = dv_idx[rels[dv_idx] == r]
                        if len(m) == 0:
                            continue
                        lg = mlp.forward_rel(x_std[m], r)
                        yt = torch.tensor(y_cls[m], dtype=torch.long, device=device)
                        dv_sum += float(F.cross_entropy(lg, yt, reduction="sum").item())
                        dv_cnt += len(m)
                    dv_l = dv_sum / max(1, dv_cnt)
                if dv_l < best_dv:
                    best_dv = dv_l
                    best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}

    mlp = FiLMClosedMLP(d_in, n_rels, rel_n_classes, hidden=1024, drop=0.3).to(device)
    mlp.load_state_dict(best_state)
    mlp.eval()

    te_top1 = np.zeros(len(te_idx), dtype=np.int64)
    te_top5 = np.zeros(len(te_idx), dtype=np.int64)
    te_nll = np.zeros(len(te_idx), dtype=np.float64)
    per_rel_acc = {}

    with torch.no_grad():
        for r in range(n_rels):
            nc = rel_n_classes[r]
            te_mask = np.nonzero(rels[te_idx] == r)[0]
            te_r = te_idx[te_mask]
            lg = mlp.forward_rel(x_std[te_r], r)
            lps = F.log_softmax(lg, dim=-1)
            yt = torch.tensor(y_cls[te_r], dtype=torch.long, device=device)
            nll_r = -lps[torch.arange(len(te_r), device=device), yt].cpu().numpy()
            top5_r = lg.topk(min(5, nc), dim=-1).indices.cpu().numpy()
            hits1 = []
            for j, ti in enumerate(te_mask):
                valid = alias_sets[te_idx[ti]]
                h1 = int(int(top5_r[j, 0]) in valid)
                h5 = int(any(int(c) in valid for c in top5_r[j]))
                te_top1[ti] = h1
                te_top5[ti] = h5
                te_nll[ti] = float(nll_r[j])
                hits1.append(h1)
            per_rel_acc[CLOSED_RELATIONS[r]] = round(float(np.mean(hits1)), 4)

    return {
        "top1": round(float(te_top1.mean()), 4),
        "top5": round(float(te_top5.mean()), 4),
        "nll": round(float(te_nll.mean()), 4),
        "per_rel_top1": per_rel_acc,
        "item_top1": te_top1,
        "item_nll": te_nll,
    }


# =============================================================================
# Track B: Continuous Answer-Embedding Regression & Within-Relation Retrieval
# =============================================================================
class FiLMContrastiveMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, n_rels: int, hidden: int = 1024, drop: float = 0.25):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.rel_gamma = nn.Embedding(n_rels, hidden)
        self.rel_beta = nn.Embedding(n_rels, hidden)
        nn.init.ones_(self.rel_gamma.weight)
        nn.init.zeros_(self.rel_beta.weight)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, d_out)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, rel_ids: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.ln1(self.fc1(x))))
        g = self.rel_gamma(rel_ids)
        b = self.rel_beta(rel_ids)
        h = self.drop(F.gelu(self.ln2(self.fc2(h * g + b))))
        return F.normalize(self.fc3(h), dim=-1)


def score_within_relation_retrieval(
    pred_te: torch.Tensor,
    y_te: torch.Tensor,
    rels_te: np.ndarray,
    obj_norm_te: list[str],
    slices: dict[str, np.ndarray],
) -> dict:
    """Cheat-proof within-relation R@1, R@5, R@10, MRR, and within-relation cosine margin."""
    pred_n = F.normalize(pred_te.float(), dim=-1)
    y_n = F.normalize(y_te.float(), dim=-1)
    n_te = pred_n.size(0)

    r1 = np.zeros(n_te, dtype=np.float64)
    r5 = np.zeros(n_te, dtype=np.float64)
    r10 = np.zeros(n_te, dtype=np.float64)
    mrr = np.zeros(n_te, dtype=np.float64)
    margin = np.zeros(n_te, dtype=np.float64)

    by_rel: dict[int, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rels_te.tolist()):
        by_rel[r].append(i)

    for r, idxs in by_rel.items():
        # Build deduplicated candidate bank of unique normalized gold answers in this relation
        uniq_objs: list[str] = []
        obj_to_c: dict[str, int] = {}
        cand_vecs = []
        for i in idxs:
            o = obj_norm_te[i]
            if o not in obj_to_c:
                obj_to_c[o] = len(uniq_objs)
                uniq_objs.append(o)
                cand_vecs.append(y_n[i])
        C = torch.stack(cand_vecs, dim=0)  # [U, d]
        P = pred_n[idxs]  # [M, d]
        sims = (P @ C.T).cpu().numpy()  # [M, U]
        n_cand = C.size(0)
        for j, i in enumerate(idxs):
            gc = obj_to_c[obj_norm_te[i]]
            g_sim = float(sims[j, gc])
            # Exact rank with tie-breaking conservative (count strictly greater + 1)
            rank = int(np.sum(sims[j] > g_sim)) + 1
            r1[i] = float(rank <= 1)
            r5[i] = float(rank <= 5)
            r10[i] = float(rank <= 10)
            mrr[i] = 1.0 / rank
            if n_cand > 1:
                neg_mean = (float(sims[j].sum()) - g_sim) / (n_cand - 1)
                margin[i] = g_sim - neg_mean
            else:
                margin[i] = 0.0

    out = {"item_r1": r1, "item_r5": r5, "item_mrr": mrr, "item_margin": margin, "slices": {}}
    for sname, sidx in slices.items():
        if len(sidx) == 0:
            continue
        out["slices"][sname] = {
            "n": int(len(sidx)),
            "r1": round(float(r1[sidx].mean()), 4),
            "r5": round(float(r5[sidx].mean()), 4),
            "r10": round(float(r10[sidx].mean()), 4),
            "mrr": round(float(mrr[sidx].mean()), 4),
            "cos_margin": round(float(margin[sidx].mean()), 5),
        }
    return out


def eval_continuous_ridge(
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    rels: np.ndarray,
    obj_norm: list[str],
    tr_idx: np.ndarray,
    dv_idx: np.ndarray,
    te_idx: np.ndarray,
    n_rels: int,
    slices: dict[str, np.ndarray],
    device: torch.device,
) -> dict:
    """Exact global-optimum per-relation dual Ridge regression via (X X^T + lam I)^{-1} Y."""
    x_std = standardize_on_train(x_all, tr_idx).to(device)
    x_std = x_std / math.sqrt(float(x_std.size(1)))
    y_n = F.normalize(y_all.float(), dim=-1).to(device)
    d_out = y_n.size(1)
    pred_te = torch.zeros((len(te_idx), d_out), dtype=torch.float32, device=device)

    for r in range(n_rels):
        tr_r = tr_idx[rels[tr_idx] == r]
        dv_r = dv_idx[rels[dv_idx] == r]
        te_mask = np.nonzero(rels[te_idx] == r)[0]
        te_r = te_idx[te_mask]
        if len(te_r) == 0:
            continue
        if len(tr_r) < 3:
            pred_te[te_mask] = y_n[tr_r].mean(dim=0, keepdim=True) if len(tr_r) > 0 else 0.0
            continue

        X_tr = x_std[tr_r]  # [N, D]
        Y_tr = y_n[tr_r]  # [N, d_out]
        X_dv = x_std[dv_r]
        Y_dv = y_n[dv_r]
        X_te = x_std[te_r]

        # Dual Gram matrices (N <= ~1700, exact eigendecomposition in <10ms!)
        # Append constant bias feature 1.0 cleanly via K + 1.0
        K_tr = (X_tr @ X_tr.T) + 1.0
        K_dv = (X_dv @ X_tr.T) + 1.0
        K_te = (X_te @ X_tr.T) + 1.0

        evals, evecs = torch.linalg.eigh(K_tr)
        evals = evals.clamp(min=0.0)
        UtY = evecs.T @ Y_tr  # [N, d_out]

        best_score = -1e9
        best_lam = 10.0
        if len(dv_r) >= 2:
            Kdv_U = K_dv @ evecs
            for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
                inv = 1.0 / (evals + lam)
                P_dv = F.normalize(Kdv_U @ (inv.unsqueeze(1) * UtY), dim=-1)
                # Tune lambda on within-relation cosine margin on dev!
                sim_mat = P_dv @ Y_dv.T
                diag = sim_mat.diag().mean()
                off = (sim_mat.sum() - sim_mat.diag().sum()) / max(1, len(dv_r) * (len(dv_r) - 1))
                sc = float((diag - off).item())
                if sc > best_score:
                    best_score = sc
                    best_lam = lam

        inv = 1.0 / (evals + best_lam)
        P_te = (K_te @ evecs) @ (inv.unsqueeze(1) * UtY)
        pred_te[te_mask] = F.normalize(P_te, dim=-1)

    return score_within_relation_retrieval(
        pred_te, y_n[te_idx], rels[te_idx], [obj_norm[i] for i in te_idx], slices
    )


def eval_continuous_mlp(
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    rels: np.ndarray,
    obj_norm: list[str],
    tr_idx: np.ndarray,
    dv_idx: np.ndarray,
    te_idx: np.ndarray,
    n_rels: int,
    slices: dict[str, np.ndarray],
    device: torch.device,
    seed: int = 42,
) -> dict:
    """2-layer FiLM MLP trained with within-relation InfoNCE contrastive loss + cosine loss."""
    x_std = standardize_on_train(x_all, tr_idx).to(device)
    x_std = x_std / math.sqrt(float(x_std.size(1)))
    y_n = F.normalize(y_all.float(), dim=-1).to(device)
    rels_t = torch.tensor(rels, dtype=torch.long, device=device)
    d_in = x_std.size(1)
    d_out = y_n.size(1)

    # Group train indices by relation for pure within-relation contrastive mini-batches
    tr_by_rel = [tr_idx[rels[tr_idx] == r] for r in range(n_rels)]
    dv_by_rel = [dv_idx[rels[dv_idx] == r] for r in range(n_rels)]
    obj_ids_map = {o: i for i, o in enumerate(sorted(set(obj_norm)))}
    obj_int = torch.tensor([obj_ids_map[o] for o in obj_norm], dtype=torch.long, device=device)

    best_dv_margin = -1e9
    best_state = None
    tau = 0.07

    for wd in (1e-2, 1e-1):
        torch.manual_seed(seed)
        mlp = FiLMContrastiveMLP(d_in, d_out, n_rels, hidden=1024, drop=0.25).to(device)
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)

        for ep in range(45):
            mlp.train()
            rng = np.random.RandomState(seed + ep)
            # Sample relation-pure batches so InfoNCE ONLY contrasts within-relation answers!
            batches = []
            for r in range(n_rels):
                arr = tr_by_rel[r]
                if len(arr) < 4:
                    continue
                p = rng.permutation(arr)
                for b0 in range(0, len(p), 128):
                    sub = p[b0 : b0 + 128]
                    if len(sub) >= 4:
                        batches.append(sub)
            rng.shuffle(batches)

            for bi in batches:
                opt.zero_grad(set_to_none=True)
                bi_t = torch.tensor(bi, dtype=torch.long, device=device)
                pred = mlp(x_std[bi_t], rels_t[bi_t])  # [B, d_out]
                tgt = y_n[bi_t]  # [B, d_out]
                logits = (pred @ tgt.T) / tau  # [B, B]
                # Mask out duplicate identical answers in batch (except diagonal) so true synonyms aren't penalized
                same_ans = obj_int[bi_t].unsqueeze(1) == obj_int[bi_t].unsqueeze(0)
                eye = torch.eye(len(bi), dtype=torch.bool, device=device)
                logits = logits.masked_fill(same_ans & ~eye, -1e9)
                labels = torch.arange(len(bi), device=device)
                loss_nce = F.cross_entropy(logits, labels)
                loss_cos = (1.0 - (pred * tgt).sum(dim=-1)).mean()
                (loss_nce + 2.0 * loss_cos).backward()
                opt.step()
            sched.step()

            if (ep + 1) % 3 == 0:
                mlp.eval()
                with torch.no_grad():
                    margins = []
                    for r in range(n_rels):
                        dr = dv_by_rel[r]
                        if len(dr) < 4:
                            continue
                        dr_t = torch.tensor(dr, dtype=torch.long, device=device)
                        p = mlp(x_std[dr_t], rels_t[dr_t])
                        t = y_n[dr_t]
                        s = p @ t.T
                        diag = s.diag().mean()
                        off = (s.sum() - s.diag().sum()) / (len(dr) * (len(dr) - 1))
                        margins.append(float((diag - off).item()) * len(dr))
                    dv_m = sum(margins) / max(1, len(dv_idx))
                if dv_m > best_dv_margin:
                    best_dv_margin = dv_m
                    best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}

    mlp = FiLMContrastiveMLP(d_in, d_out, n_rels, hidden=1024, drop=0.25).to(device)
    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        te_t = torch.tensor(te_idx, dtype=torch.long, device=device)
        pred_te = mlp(x_std[te_t], rels_t[te_t])

    return score_within_relation_retrieval(
        pred_te, y_n[te_idx], rels[te_idx], [obj_norm[i] for i in te_idx], slices
    )


def paired_sig(a: np.ndarray, b: np.ndarray, *, binary: bool = False) -> dict:
    diff = a - b
    mean_d = float(diff.mean())
    if binary:
        w = int(np.sum((a > 0.5) & (b < 0.5)))
        l = int(np.sum((a < 0.5) & (b > 0.5)))
        p = float(stats.binomtest(w, w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
        return {"delta": round(mean_d, 4), "wins": w, "losses": l, "p": float(f"{p:.3e}")}
    if len(diff) < 2 or float(diff.std()) < 1e-12:
        return {"delta": round(mean_d, 5), "t": 0.0, "p": 1.0}
    res = stats.ttest_rel(a, b)
    return {"delta": round(mean_d, 5), "t": round(float(res.statistic), 2), "p": float(f"{float(res.pvalue):.3e}")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/ces/nemosand/models/Qwen3.5-4B")
    ap.add_argument("--donor-tok-id", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--donor-dir", default="/home/ces/nemosand/data/ds41_donor_weights")
    ap.add_argument("--engram-file", default="/home/ces/nemosand/data/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file")
    ap.add_argument("--meta-json", default="/home/ces/nemosand/data/adapter_v010/nemosand-m4-sparse-adapter-v0.1.0/ds41_engram_meta.json")
    ap.add_argument("--token-map-bin", default="/home/ces/nemosand/data/adapter_v010/nemosand-m4-sparse-adapter-v0.1.0/ds41_token_map.bin")
    ap.add_argument("--sealed-popqa", default="/home/ces/nemosand/data/df_v1/sealed_qa/popqa-1000.jsonl")
    ap.add_argument("--c2-wins-json", default="/home/ces/nemosand/NemoSand/results/control2_win_indices.json")
    ap.add_argument("--out-dir", default="/home/ces/nemosand/NemoSand/results/probe2a")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    # 1. Load full PopQA + sealed PopQA-1000 + Control 2 win indices
    print("[probe2a] Loading PopQA (14,267) + sealed popqa-1000 + Control 2 win indices ...", flush=True)
    pq = load_dataset("akariasai/PopQA", split="test")
    pq_by_id = {str(r["id"]): dict(r) for r in pq}
    sealed_rows = [json.loads(l) for l in pathlib.Path(args.sealed_popqa).read_text(encoding="utf-8").splitlines() if l.strip()]
    c2_wins = json.loads(pathlib.Path(args.c2_wins_json).read_text(encoding="utf-8"))
    c2_popqa_win_set = set(c2_wins["popqa_wins"])
    c2_d3_8_win_set = set(c2_wins["popqa_d3_8_wins"])
    c2_l14_win_set = set(c2_wins["popqa_l14_wins"])

    # Sealed test items (exact 1000 rows from sealed popqa-1000, enriched with prop/subj/obj from full PopQA)
    sealed_ids = set()
    sealed_subj_norms = set()
    sealed_subj_ids = set()
    test_records = []
    for row_idx, sr in enumerate(sealed_rows):
        sid = str(sr["id"])
        full_r = pq_by_id[sid]
        sealed_ids.add(sid)
        sealed_subj_norms.add(norm_str(full_r["subj"]))
        sealed_subj_ids.add(str(full_r["subj_id"]))
        test_records.append({
            "split": "test",
            "sealed_row": row_idx,
            "id": sid,
            "subj": full_r["subj"],
            "subj_norm": norm_str(full_r["subj"]),
            "subj_id": str(full_r["subj_id"]),
            "prop": full_r["prop"],
            "obj": full_r["obj"],
            "obj_norm": norm_str(full_r["obj"]),
            "possible_answers": parse_possible_answers(full_r["possible_answers"]),
            "question": full_r["question"],
            "decile": int(sr["popularity_decile"]),
            "c2_win": row_idx in c2_popqa_win_set,
            "c2_d3_8_win": row_idx in c2_d3_8_win_set,
            "c2_l14_win": row_idx in c2_l14_win_set,
        })

    # Strictly entity-disjoint train+dev pool from remaining PopQA rows
    pool_records = []
    dropped_overlap = 0
    for r in pq:
        if not r.get("subj") or not r.get("obj") or not r.get("prop") or not r.get("question"):
            dropped_overlap += 1
            continue
        sid = str(r["id"])
        sn = norm_str(r["subj"])
        suid = str(r["subj_id"])
        if not sn or sid in sealed_ids or sn in sealed_subj_norms or suid in sealed_subj_ids:
            dropped_overlap += 1
            continue
        pool_records.append({
            "split": "pool",
            "sealed_row": -1,
            "id": sid,
            "subj": r["subj"],
            "subj_norm": sn,
            "subj_id": suid,
            "prop": r["prop"],
            "obj": r["obj"],
            "obj_norm": norm_str(r["obj"]),
            "possible_answers": parse_possible_answers(r["possible_answers"]),
            "question": r["question"],
            "decile": -1,
            "c2_win": False,
            "c2_d3_8_win": False,
            "c2_l14_win": False,
        })

    # Entity-grouped 85/15 train/dev split (strictly disjoint on subj_norm & subj_id!)
    rng = random.Random(args.seed)
    pool_subjs = sorted({r["subj_norm"] for r in pool_records})
    rng.shuffle(pool_subjs)
    n_dv_subj = int(0.15 * len(pool_subjs))
    dv_subj_set = set(pool_subjs[:n_dv_subj])
    # Also sweep any matching subj_id into dev so subj_id is strictly disjoint too
    dv_subj_ids = {r["subj_id"] for r in pool_records if r["subj_norm"] in dv_subj_set}
    for r in pool_records:
        if r["subj_norm"] in dv_subj_set or r["subj_id"] in dv_subj_ids:
            r["split"] = "dev"
        else:
            r["split"] = "train"

    records = pool_records + test_records
    tr_idx = np.array([i for i, r in enumerate(records) if r["split"] == "train"], dtype=np.int64)
    dv_idx = np.array([i for i, r in enumerate(records) if r["split"] == "dev"], dtype=np.int64)
    te_idx = np.array([i for i, r in enumerate(records) if r["split"] == "test"], dtype=np.int64)

    # Ironclad zero-overlap assertions
    tr_sn = {records[i]["subj_norm"] for i in tr_idx}
    dv_sn = {records[i]["subj_norm"] for i in dv_idx}
    te_sn = {records[i]["subj_norm"] for i in te_idx}
    tr_si = {records[i]["subj_id"] for i in tr_idx}
    dv_si = {records[i]["subj_id"] for i in dv_idx}
    te_si = {records[i]["subj_id"] for i in te_idx}
    assert len(tr_sn & te_sn) == 0 and len(dv_sn & te_sn) == 0 and len(tr_sn & dv_sn) == 0
    assert len(tr_si & te_si) == 0 and len(dv_si & te_si) == 0 and len(tr_si & dv_si) == 0
    print(
        f"[probe2a] Entity-disjoint splits VERIFIED: train={len(tr_idx)} dev={len(dv_idx)} "
        f"sealed_test={len(te_idx)} (dropped {dropped_overlap} sealed/overlapping rows)",
        flush=True,
    )

    all_props = sorted({r["prop"] for r in records})
    prop_to_id = {p: i for i, p in enumerate(all_props)}
    rels = np.array([prop_to_id[r["prop"]] for r in records], dtype=np.int64)
    obj_norm = [r["obj_norm"] for r in records]

    # 2. Extract NATIVE DS4.1 Engram features (L1 & L14, true & sham, last token & entity-span mean)
    print("[probe2a] Hashing & fetching DS4.1 native Q8_0 Engram rows (L1 & L14, true & sham) ...", flush=True)
    meta = load_ds41_engram_meta(args.meta_json)
    token_map = load_token_map_bin(args.token_map_bin)
    pad_mapped = int(meta.get("engram_pad_mapped_id", 2))
    don_tok = AutoTokenizer.from_pretrained(args.donor_tok_id, trust_remote_code=True)
    table = EngramMmapTable(
        args.engram_file,
        data_offset=int(meta["engram_data_offset"]),
        num_rows=int(meta["engram_ne1"]),
        head_dim=int(meta["ple_head_dim"]),
    )

    n_all = len(records)
    l1_last_ids = np.zeros((n_all, 24), dtype=np.int64)
    l14_last_ids = np.zeros((n_all, 24), dtype=np.int64)
    l1_sham_ids = np.zeros((n_all, 24), dtype=np.int64)
    l14_sham_ids = np.zeros((n_all, 24), dtype=np.int64)

    # Collect span rows in flat list + offsets for fast vectorized dequant + mean-pooling
    l1_span_flat = []
    l14_span_flat = []
    span_offsets = [0]
    exact_matches = 0

    for i, r in enumerate(records):
        d_ids, span, ex = find_entity_token_span(don_tok, r["question"], r["subj"])
        exact_matches += int(ex)
        last1, sp1 = compute_entity_slot_rows(d_ids, span, token_map=token_map, pad_mapped=pad_mapped, meta=meta, slot=0, shuffled=False)
        last14, sp14 = compute_entity_slot_rows(d_ids, span, token_map=token_map, pad_mapped=pad_mapped, meta=meta, slot=1, shuffled=False)
        sh1, _ = compute_entity_slot_rows(d_ids, span, token_map=token_map, pad_mapped=pad_mapped, meta=meta, slot=0, shuffled=True, shuffle_seed=142)
        sh14, _ = compute_entity_slot_rows(d_ids, span, token_map=token_map, pad_mapped=pad_mapped, meta=meta, slot=1, shuffled=True, shuffle_seed=142)
        l1_last_ids[i] = last1
        l14_last_ids[i] = last14
        l1_sham_ids[i] = sh1
        l14_sham_ids[i] = sh14
        l1_span_flat.append(sp1)
        l14_span_flat.append(sp14)
        span_offsets.append(span_offsets[-1] + len(span))

    print(f"[probe2a] DS4.1 entity span char-exact matches: {exact_matches}/{n_all} ({100*exact_matches/n_all:.1f}%)", flush=True)

    # Vectorized mmap fetch
    e_l1_last_np = fetch_rows_fast(table, l1_last_ids).reshape(n_all, 6144)
    e_l14_last_np = fetch_rows_fast(table, l14_last_ids).reshape(n_all, 6144)
    e_l1_sham_np = fetch_rows_fast(table, l1_sham_ids).reshape(n_all, 6144)
    e_l14_sham_np = fetch_rows_fast(table, l14_sham_ids).reshape(n_all, 6144)

    l1_sp_arr = np.concatenate(l1_span_flat, axis=0)
    l14_sp_arr = np.concatenate(l14_span_flat, axis=0)
    e_l1_sp_flat = fetch_rows_fast(table, l1_sp_arr).reshape(-1, 6144)
    e_l14_sp_flat = fetch_rows_fast(table, l14_sp_arr).reshape(-1, 6144)
    e_l1_span_np = np.zeros((n_all, 6144), dtype=np.float32)
    e_l14_span_np = np.zeros((n_all, 6144), dtype=np.float32)
    for i in range(n_all):
        a, b = span_offsets[i], span_offsets[i + 1]
        e_l1_span_np[i] = e_l1_sp_flat[a:b].mean(axis=0)
        e_l14_span_np[i] = e_l14_sp_flat[a:b].mean(axis=0)
    del e_l1_sp_flat, e_l14_sp_flat, l1_span_flat, l14_span_flat
    table.close()

    # Project through donor W_V and W_K on GPU (fast, exact!) + build DS4.1 answer embeddings
    print("[probe2a] Projecting donor v_L1/v_L14/k_L1/k_L14 + DS4.1 answer embeddings ...", flush=True)
    donor_dir = pathlib.Path(args.donor_dir)
    w_v1 = torch.from_numpy(np.load(donor_dir / "l1_w_v_f16.npy")).to(device=device, dtype=torch.float16)
    w_v14 = torch.from_numpy(np.load(donor_dir / "l14_w_v_f16.npy")).to(device=device, dtype=torch.float16)
    w_k1_mean = torch.from_numpy(np.load(donor_dir / "l1_w_k_f16.npy")).float().mean(dim=0).to(device=device, dtype=torch.float16)
    w_k14_mean = torch.from_numpy(np.load(donor_dir / "l14_w_k_f16.npy")).float().mean(dim=0).to(device=device, dtype=torch.float16)

    def proj_mat(e_np: np.ndarray, w: torch.Tensor) -> torch.Tensor:
        out = torch.empty((e_np.shape[0], w.size(0)), dtype=torch.float16)
        with torch.no_grad():
            for b0 in range(0, e_np.shape[0], 1024):
                eb = torch.from_numpy(e_np[b0 : b0 + 1024]).to(device=device, dtype=torch.float16)
                out[b0 : b0 + 1024] = (eb @ w.T).cpu()
        return out

    v_l1_last = proj_mat(e_l1_last_np, w_v1)
    v_l14_last = proj_mat(e_l14_last_np, w_v14)
    v_l1_sham = proj_mat(e_l1_sham_np, w_v1)
    v_l14_sham = proj_mat(e_l14_sham_np, w_v14)
    k_l1_last = proj_mat(e_l1_last_np, w_k1_mean)
    k_l14_last = proj_mat(e_l14_last_np, w_k14_mean)
    del w_v1, w_v14, w_k1_mean, w_k14_mean

    # DS4.1 target answer embeddings (5120-d mean of token embeddings for gold obj)
    ds_emb = np.load(donor_dir / "ds41_embed_f16.npy", mmap_mode="r")
    y_ds41 = torch.zeros((n_all, 5120), dtype=torch.float32)
    for i, r in enumerate(records):
        a_ids = don_tok.encode(" " + r["obj"].strip(), add_special_tokens=False)
        if not a_ids:
            a_ids = don_tok.encode(r["obj"].strip(), add_special_tokens=False) or [0]
        vec = np.asarray(ds_emb[a_ids], dtype=np.float32).mean(axis=0)
        y_ds41[i] = torch.from_numpy(vec)
    y_ds41 = F.normalize(y_ds41, dim=-1)
    del ds_emb

    # Keep raw e tensors in FP16 on CPU to save RAM
    e_l1_last = torch.from_numpy(e_l1_last_np).to(torch.float16)
    e_l1_span = torch.from_numpy(e_l1_span_np).to(torch.float16)
    e_l14_last = torch.from_numpy(e_l14_last_np).to(torch.float16)
    e_l14_span = torch.from_numpy(e_l14_span_np).to(torch.float16)
    e_l1_sham = torch.from_numpy(e_l1_sham_np).to(torch.float16)
    e_l14_sham = torch.from_numpy(e_l14_sham_np).to(torch.float16)
    del e_l1_last_np, e_l1_span_np, e_l14_last_np, e_l14_span_np, e_l1_sham_np, e_l14_sham_np

    # 3. Extract frozen Qwen3.5-4B entity hidden states (L15+L23) + question-end (L31) + Qwen answer embeddings
    print("[probe2a] Extracting frozen FP16 Qwen3.5-4B entity & question-end hidden states ...", flush=True)
    rec_tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float16, trust_remote_code=True).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Qwen target answer embeddings (2560-d)
    q_emb_w = model.model.embed_tokens.weight.detach().float().cpu()
    y_qwen = torch.zeros((n_all, q_emb_w.size(1)), dtype=torch.float32)
    for i, r in enumerate(records):
        a_ids = rec_tok.encode(" " + r["obj"].strip(), add_special_tokens=False) or [0]
        y_qwen[i] = q_emb_w[a_ids].mean(dim=0)
    y_qwen = F.normalize(y_qwen, dim=-1)
    del q_emb_w

    # Hook layers 15, 23, 31 to grab hidden states cleanly without storing all 32 layers
    captured: dict[int, torch.Tensor] = {}
    def mk_cap(li: int):
        def hk(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[li] = h.detach()
        return hk
    hdls = [model.model.layers[li].register_forward_hook(mk_cap(li)) for li in (15, 23, 31)]

    q_ids_list = []
    q_ent_last = []
    q_exact = 0
    for r in records:
        ids, span, ex = find_entity_token_span(rec_tok, r["question"], r["subj"])
        q_exact += int(ex)
        q_ids_list.append(ids)
        q_ent_last.append(span[-1])
    print(f"[probe2a] Qwen3.5 entity span char-exact matches: {q_exact}/{n_all} ({100*q_exact/n_all:.1f}%)", flush=True)

    qwen_h_ent = torch.empty((n_all, 5120), dtype=torch.float16)
    qwen_h_qend = torch.empty((n_all, 2560), dtype=torch.float16)
    pad_id = int(rec_tok.eos_token_id if rec_tok.eos_token_id is not None else 0)

    # Sort by length for fast minimal-padding batching
    order = sorted(range(n_all), key=lambda i: len(q_ids_list[i]))
    with torch.no_grad():
        for b0 in range(0, n_all, 64):
            bi = order[b0 : b0 + 64]
            lens = [len(q_ids_list[i]) for i in bi]
            ml = max(lens)
            x = torch.full((len(bi), ml), pad_id, dtype=torch.long, device=device)
            for j, i in enumerate(bi):
                x[j, : lens[j]] = torch.tensor(q_ids_list[i], dtype=torch.long, device=device)
            _ = model(input_ids=x, use_cache=False)
            h15, h23, h31 = captured[15], captured[23], captured[31]
            for j, i in enumerate(bi):
                ep = q_ent_last[i]
                qp = lens[j] - 1
                qwen_h_ent[i, :2560] = h15[j, ep].cpu()
                qwen_h_ent[i, 2560:] = h23[j, ep].cpu()
                qwen_h_qend[i] = h31[j, qp].cpu()

    for h in hdls:
        h.remove()
    del model, captured
    torch.cuda.empty_cache()
    print(f"[probe2a] Feature extraction complete in {time.perf_counter() - t0:.1f}s!", flush=True)

    # 4. Per-block train-fitted centering + unit-L2-energy normalization (prevents dim/scale dominance in combos!)
    def norm_block(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        mu = tf[tr_idx].mean(dim=0, keepdim=True)
        tc = tf - mu
        l2 = tc[tr_idx].norm(dim=-1).mean().clamp(min=1e-6)
        return (tc / l2).to(torch.float16)

    nb = {
        "e_l1_last": norm_block(e_l1_last),
        "e_l1_span": norm_block(e_l1_span),
        "e_l14_last": norm_block(e_l14_last),
        "e_l14_span": norm_block(e_l14_span),
        "e_l1_sham": norm_block(e_l1_sham),
        "e_l14_sham": norm_block(e_l14_sham),
        "v_l1_last": norm_block(v_l1_last),
        "v_l14_last": norm_block(v_l14_last),
        "v_l1_sham": norm_block(v_l1_sham),
        "v_l14_sham": norm_block(v_l14_sham),
        "k_l1_last": norm_block(k_l1_last),
        "k_l14_last": norm_block(k_l14_last),
        "qwen_h_ent": norm_block(qwen_h_ent),
        "qwen_h_qend": norm_block(qwen_h_qend),
    }
    del e_l1_last, e_l1_span, e_l14_last, e_l14_span, e_l1_sham, e_l14_sham
    del v_l1_last, v_l14_last, v_l1_sham, v_l14_sham, k_l1_last, k_l14_last, qwen_h_ent, qwen_h_qend

    def cat_eq(*blocks: torch.Tensor) -> torch.Tensor:
        return torch.cat(blocks, dim=-1)

    e_all_blk = norm_block(cat_eq(nb["e_l1_last"], nb["e_l1_span"], nb["e_l14_last"], nb["e_l14_span"]))
    v_both_blk = norm_block(cat_eq(nb["v_l1_last"], nb["v_l14_last"]))

    feature_sets: dict[str, torch.Tensor] = {
        "sham_e_L1_L14": cat_eq(nb["e_l1_sham"], nb["e_l14_sham"]),
        "sham_v_L1_L14": cat_eq(nb["v_l1_sham"], nb["v_l14_sham"]),
        "e_L1_last": nb["e_l1_last"],
        "e_L1_span": nb["e_l1_span"],
        "e_L14_last": nb["e_l14_last"],
        "e_L1_L14_last": cat_eq(nb["e_l1_last"], nb["e_l14_last"]),
        "e_L1_L14_last_span": e_all_blk,
        "v_L1_last": nb["v_l1_last"],
        "v_L14_last": nb["v_l14_last"],
        "v_L1_L14_last": v_both_blk,
        "k_L1_L14_last": cat_eq(nb["k_l1_last"], nb["k_l14_last"]),
        "kv_L1_L14_last": cat_eq(nb["v_l1_last"], nb["v_l14_last"], nb["k_l1_last"], nb["k_l14_last"]),
        "qwen_h_ent": nb["qwen_h_ent"],
        "qwen_h_qend": nb["qwen_h_qend"],
        "qwen_h_qend+v_L1_L14": cat_eq(nb["qwen_h_qend"], v_both_blk),
        "qwen_h_qend+e_L1_L14_all": cat_eq(nb["qwen_h_qend"], e_all_blk),
    }

    # 5. Prepare Track A (Closed-class 5 recurring relations)
    closed_rel_map = {p: i for i, p in enumerate(CLOSED_RELATIONS)}
    c_tr = np.array([i for i in tr_idx if records[i]["prop"] in closed_rel_map], dtype=np.int64)
    c_dv = np.array([i for i in dv_idx if records[i]["prop"] in closed_rel_map], dtype=np.int64)
    c_te = np.array([i for i in te_idx if records[i]["prop"] in closed_rel_map], dtype=np.int64)
    c_rels = np.array([closed_rel_map.get(r["prop"], -1) for r in records], dtype=np.int64)

    # Build per-relation class vocab strictly from train (+ UNK class index = last)
    rel_vocab: list[dict[str, int]] = []
    rel_n_classes: list[int] = []
    y_cls = np.full(n_all, -1, dtype=np.int64)
    alias_sets: list[set[int]] = [set() for _ in range(n_all)]
    for r_id, prop in enumerate(CLOSED_RELATIONS):
        cnts = collections.Counter(records[i]["obj_norm"] for i in c_tr if records[i]["prop"] == prop)
        # Keep every answer occurring >= 2 times in train as its own class + UNK bucket
        classes = [o for o, c in cnts.most_common() if c >= 2]
        vmap = {o: j for j, o in enumerate(classes)}
        unk_id = len(classes)
        rel_vocab.append(vmap)
        rel_n_classes.append(unk_id + 1)
        for i in range(n_all):
            if records[i]["prop"] != prop:
                continue
            y_cls[i] = vmap.get(records[i]["obj_norm"], unk_id)
            al = set()
            for a in [records[i]["obj"]] + records[i]["possible_answers"]:
                an = norm_str(a)
                if an in vmap:
                    al.add(vmap[an])
            # Only credit genuine known-class predictions (never credit predicting UNK!)
            alias_sets[i] = al

    c_te_c2_win_mask = np.array([records[i]["c2_win"] for i in c_te], dtype=bool)
    c_te_d3_8_mask = np.array([3 <= records[i]["decile"] <= 8 for i in c_te], dtype=bool)
    in_vocab_rate = float(np.mean([len(alias_sets[i]) > 0 for i in c_te]))
    print(
        f"[probe2a] Track A (5 closed rels): train={len(c_tr)} dev={len(c_dv)} test={len(c_te)} "
        f"(d3-8={int(c_te_d3_8_mask.sum())}, c2_wins={int(c_te_c2_win_mask.sum())}, test_in_vocab={100*in_vocab_rate:.1f}%)",
        flush=True,
    )

    # 6. Prepare Track B evaluation slices (relative to te_idx)
    closed_set = set(CLOSED_RELATIONS)
    te_slices = {
        "sealed_all": np.arange(len(te_idx)),
        "sealed_d3_8": np.nonzero([3 <= records[i]["decile"] <= 8 for i in te_idx])[0],
        "sealed_closed": np.nonzero([records[i]["prop"] in closed_set for i in te_idx])[0],
        "sealed_open": np.nonzero([records[i]["prop"] not in closed_set for i in te_idx])[0],
        "c2_popqa_wins": np.nonzero([records[i]["c2_win"] for i in te_idx])[0],
        "c2_d3_8_wins": np.nonzero([records[i]["c2_d3_8_win"] for i in te_idx])[0],
        "c2_l14_wins": np.nonzero([records[i]["c2_l14_win"] for i in te_idx])[0],
    }
    print("[probe2a] Track B slice sizes:", {k: len(v) for k, v in te_slices.items()}, flush=True)

    results: dict = {
        "splits": {
            "train": int(len(tr_idx)),
            "dev": int(len(dv_idx)),
            "sealed_test": int(len(te_idx)),
            "dropped_overlap": int(dropped_overlap),
            "closed_train": int(len(c_tr)),
            "closed_dev": int(len(c_dv)),
            "closed_test": int(len(c_te)),
            "closed_test_in_vocab_rate": round(in_vocab_rate, 4),
            "track_b_slices": {k: int(len(v)) for k, v in te_slices.items()},
        },
        "track_a_closed": {"linear": {}, "mlp": {}},
        "track_b_ds41_emb": {"ridge": {}, "mlp_infonce": {}},
        "track_b_qwen_emb": {"ridge": {}, "mlp_infonce": {}},
        "significance": {},
    }

    # Keep per-item arrays for significance tests
    ta_lin_items: dict[str, dict] = {}
    ta_mlp_items: dict[str, dict] = {}
    tb_ds_r_items: dict[str, dict] = {}
    tb_ds_m_items: dict[str, dict] = {}
    tb_qw_r_items: dict[str, dict] = {}
    tb_qw_m_items: dict[str, dict] = {}

    for fname, x_feat in feature_sets.items():
        tf = time.perf_counter()
        # Track A Linear & MLP
        a_lin = eval_closed_linear(x_feat, c_rels, y_cls, alias_sets, c_tr, c_dv, c_te, rel_n_classes, device)
        a_mlp = eval_closed_mlp(x_feat, c_rels, y_cls, alias_sets, c_tr, c_dv, c_te, rel_n_classes, device, seed=args.seed)
        ta_lin_items[fname] = a_lin
        ta_mlp_items[fname] = a_mlp

        for store, res_obj in [(results["track_a_closed"]["linear"], a_lin), (results["track_a_closed"]["mlp"], a_mlp)]:
            store[fname] = {
                "top1": res_obj["top1"],
                "top5": res_obj["top5"],
                "nll": res_obj["nll"],
                "d3_8_top1": round(float(res_obj["item_top1"][c_te_d3_8_mask].mean()), 4),
                "c2_wins_top1": round(float(res_obj["item_top1"][c_te_c2_win_mask].mean()), 4),
                "per_rel_top1": res_obj["per_rel_top1"],
            }

        # Track B (DS4.1 5120-d target): Exact Dual Ridge & FiLM InfoNCE MLP
        b_ds_r = eval_continuous_ridge(x_feat, y_ds41, rels, obj_norm, tr_idx, dv_idx, te_idx, len(all_props), te_slices, device)
        b_ds_m = eval_continuous_mlp(x_feat, y_ds41, rels, obj_norm, tr_idx, dv_idx, te_idx, len(all_props), te_slices, device, seed=args.seed)
        tb_ds_r_items[fname] = b_ds_r
        tb_ds_m_items[fname] = b_ds_m
        results["track_b_ds41_emb"]["ridge"][fname] = b_ds_r["slices"]
        results["track_b_ds41_emb"]["mlp_infonce"][fname] = b_ds_m["slices"]

        # Track B (Qwen 2560-d target): Exact Dual Ridge & FiLM InfoNCE MLP
        b_qw_r = eval_continuous_ridge(x_feat, y_qwen, rels, obj_norm, tr_idx, dv_idx, te_idx, len(all_props), te_slices, device)
        b_qw_m = eval_continuous_mlp(x_feat, y_qwen, rels, obj_norm, tr_idx, dv_idx, te_idx, len(all_props), te_slices, device, seed=args.seed)
        tb_qw_r_items[fname] = b_qw_r
        tb_qw_m_items[fname] = b_qw_m
        results["track_b_qwen_emb"]["ridge"][fname] = b_qw_r["slices"]
        results["track_b_qwen_emb"]["mlp_infonce"][fname] = b_qw_m["slices"]

        print(
            f"[probe2a] {fname:24s} ({time.perf_counter()-tf:4.1f}s) | "
            f"Closed Lin={a_lin['top1']:.3f} MLP={a_mlp['top1']:.3f} | "
            f"DS41-MRR(all/open/c2d38) R={b_ds_r['slices']['sealed_all']['mrr']:.3f}/"
            f"{b_ds_r['slices']['sealed_open']['mrr']:.3f}/{b_ds_r['slices']['c2_d3_8_wins']['mrr']:.3f} "
            f"M={b_ds_m['slices']['sealed_all']['mrr']:.3f}/"
            f"{b_ds_m['slices']['sealed_open']['mrr']:.3f}/{b_ds_m['slices']['c2_d3_8_wins']['mrr']:.3f} | "
            f"cosM(R/M)={b_ds_r['slices']['sealed_all']['cos_margin']:+.4f}/{b_ds_m['slices']['sealed_all']['cos_margin']:+.4f}",
            flush=True,
        )

    # 7. Paired significance tests for key contrasts (donor vs sham, linear vs MLP, qwen+donor vs qwen)
    key_pairs = [
        ("e_L1_L14_last_span", "sham_e_L1_L14"),
        ("v_L1_L14_last", "sham_v_L1_L14"),
        ("kv_L1_L14_last", "sham_v_L1_L14"),
        ("e_L1_last", "sham_e_L1_L14"),
        ("e_L14_last", "sham_e_L1_L14"),
        ("qwen_h_qend+v_L1_L14", "qwen_h_qend"),
        ("qwen_h_qend+e_L1_L14_all", "qwen_h_qend"),
        ("e_L1_L14_last_span", "qwen_h_qend"),
    ]
    for a, b in key_pairs:
        tag = f"{a}__vs__{b}"
        results["significance"][tag] = {
            "track_a_lin_top1": paired_sig(ta_lin_items[a]["item_top1"], ta_lin_items[b]["item_top1"], binary=True),
            "track_a_mlp_top1": paired_sig(ta_mlp_items[a]["item_top1"], ta_mlp_items[b]["item_top1"], binary=True),
            "track_b_ds41_ridge_mrr_all": paired_sig(tb_ds_r_items[a]["item_mrr"], tb_ds_r_items[b]["item_mrr"]),
            "track_b_ds41_mlp_mrr_all": paired_sig(tb_ds_m_items[a]["item_mrr"], tb_ds_m_items[b]["item_mrr"]),
            "track_b_ds41_ridge_mrr_open": paired_sig(
                tb_ds_r_items[a]["item_mrr"][te_slices["sealed_open"]],
                tb_ds_r_items[b]["item_mrr"][te_slices["sealed_open"]],
            ),
            "track_b_ds41_mlp_mrr_open": paired_sig(
                tb_ds_m_items[a]["item_mrr"][te_slices["sealed_open"]],
                tb_ds_m_items[b]["item_mrr"][te_slices["sealed_open"]],
            ),
            "track_b_ds41_ridge_mrr_c2_d38": paired_sig(
                tb_ds_r_items[a]["item_mrr"][te_slices["c2_d3_8_wins"]],
                tb_ds_r_items[b]["item_mrr"][te_slices["c2_d3_8_wins"]],
            ),
            "track_b_ds41_mlp_mrr_c2_d38": paired_sig(
                tb_ds_m_items[a]["item_mrr"][te_slices["c2_d3_8_wins"]],
                tb_ds_m_items[b]["item_mrr"][te_slices["c2_d3_8_wins"]],
            ),
            "track_b_ds41_ridge_margin_all": paired_sig(tb_ds_r_items[a]["item_margin"], tb_ds_r_items[b]["item_margin"]),
            "track_b_ds41_mlp_margin_all": paired_sig(tb_ds_m_items[a]["item_margin"], tb_ds_m_items[b]["item_margin"]),
            "track_b_qwen_mlp_mrr_all": paired_sig(tb_qw_m_items[a]["item_mrr"], tb_qw_m_items[b]["item_mrr"]),
        }

    # Linear vs MLP direct comparison for top donor features
    for fname in ("e_L1_L14_last_span", "v_L1_L14_last", "qwen_h_qend", "qwen_h_qend+e_L1_L14_all"):
        results["significance"][f"MLP_vs_LIN__{fname}"] = {
            "track_a_top1": paired_sig(ta_mlp_items[fname]["item_top1"], ta_lin_items[fname]["item_top1"], binary=True),
            "track_b_ds41_mrr_all": paired_sig(tb_ds_m_items[fname]["item_mrr"], tb_ds_r_items[fname]["item_mrr"]),
            "track_b_ds41_mrr_open": paired_sig(
                tb_ds_m_items[fname]["item_mrr"][te_slices["sealed_open"]],
                tb_ds_r_items[fname]["item_mrr"][te_slices["sealed_open"]],
            ),
            "track_b_ds41_margin_all": paired_sig(tb_ds_m_items[fname]["item_margin"], tb_ds_r_items[fname]["item_margin"]),
        }

    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_path = out_dir / "probe2a_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[probe2a] ALL DONE in {results['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
