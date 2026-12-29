# CANN (Ascend) fused CSA2 kernels for Megatron — reusable wrappers.
#
# Aligned to the proven multi-doc contract (probe_csa2_packed{,_bwd}.py PASS, ratios 1&2,
# forward+backward exact, cross-doc isolation verified):
#   compact TND with ACTUAL cu_seqlens; document-local cmp indices; per-doc compression
#   boundaries; cmp_residual_kv=[n%ratio] (only ratio!=1); ori_mask_mode=4 / cmp_mask_mode=3
#   / ori_win_left=win-1; NO cmp_topk_length; separate grad metadata + actual forward LSE.
# Tensors must be compacted (padding rows removed) by the caller before invoking.

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import cann_ops_transformer  # noqa: F401
    _HAVE_CANN = True
except Exception:  # pragma: no cover
    _HAVE_CANN = False


def _ops():
    return torch.ops.cann_ops_transformer


def cann_indexer_topk(
    q: torch.Tensor,          # (T, Hq, D) bf16, compact
    k: torch.Tensor,          # (Tk, D) bf16, compact compressed indexer keys
    w: torch.Tensor,          # (T, Hq) fp32, ALREADY scaled by caller
    topk: int,
    ratio: int,
    cu_q: torch.Tensor,       # actual
    cu_k: torch.Tensor,       # actual compressed
    max_q: int,
    max_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CANN lightning_indexer -> document-local top-k indices (T, topk) int32 + lengths (T,)."""
    ops = _ops()
    w = w.float()
    T, Hq, D = q.shape
    Tk = k.shape[0]
    topk = min(int(topk), Tk)
    kk = k.unsqueeze(1)
    resid = (cu_q.diff() - cu_k.diff() * ratio).to(torch.int32) if ratio != 1 else None
    md_kw = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, batch_size=int(cu_q.numel() - 1),
                 max_seqlen_q=max_q, max_seqlen_k=max_k, layout_q="TND", layout_k="TND",
                 mask_mode=3, cmp_ratio=ratio)
    idx_kw = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max_q,
                  layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=ratio, return_value=0)
    if resid is not None:
        md_kw["cmp_residual_k"] = resid
        idx_kw["cmp_residual_k"] = resid
    md = ops.lightning_indexer_metadata(Hq, 1, D, topk, **md_kw)
    idx, _ = ops.lightning_indexer(q, kk, w, topk, metadata=md, **idx_kw)
    idx = idx.to(torch.int32)
    if idx.ndim == 3:
        idx = idx[:, 0, :]
    length = (idx >= 0).sum(-1).to(torch.int32)
    return idx, length


def _attn_common(cu_q, cu_cmp, resid, ratio, win):
    # kwargs accepted by sparse_flash_mla AND sparse_flash_mla_grad (no batch_size/max_seqlen).
    c = dict(cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_q, cu_seqlens_cmp_kv=cu_cmp,
             cmp_ratio=ratio, ori_mask_mode=4, cmp_mask_mode=3,
             ori_win_left=win - 1, ori_win_right=0, layout_q="TND", layout_kv="TND")
    if resid is not None:
        c["cmp_residual_kv"] = resid
    return c


def _attn_md_extra(cu_q, topk, max_q, max_cmp):
    # metadata-only kwargs (sparse_flash_mla_metadata / sparse_flash_mla_grad_metadata).
    return dict(batch_size=int(cu_q.numel() - 1), max_seqlen_q=max_q,
                max_seqlen_ori_kv=max_q, max_seqlen_cmp_kv=max_cmp,
                ori_topk=0, cmp_topk=topk, has_ori_kv=True, has_cmp_kv=True)


class CannSparseAttnFunc(torch.autograd.Function):
    """Full-mode CANN sparse attention on COMPACT tensors: ori(window)+cmp(top-k)+sink.

    query (T,H,D), ori_kv (T,Hkv,D), cmp_kv (Tc,Hkv,D), cmp_indices (T,1,topk) document-local,
    sinks (H,) fp32, actual cu_seqlens. Returns (T,H,D). No cmp_topk_length.
    """

    @staticmethod
    def forward(ctx, query, ori_kv, cmp_kv, cmp_indices, sinks, softmax_scale,
                ratio, win, cu_q, cu_cmp, resid, topk, max_q, max_cmp):
        ops = _ops()
        H, D = query.shape[1], query.shape[2]
        Hkv = ori_kv.shape[1]
        common = _attn_common(cu_q, cu_cmp, resid, ratio, win)
        md_extra = _attn_md_extra(cu_q, topk, max_q, max_cmp)
        import os
        if os.environ.get("CANN_DEBUG"):
            try:
                torch.save(dict(q_shape=tuple(query.shape), ori_shape=tuple(ori_kv.shape),
                                cmp_shape=tuple(cmp_kv.shape), cmp_indices=cmp_indices.detach().cpu(),
                                sinks=sinks.detach().cpu(), cu_q=cu_q.detach().cpu(),
                                cu_cmp=cu_cmp.detach().cpu(),
                                resid=None if resid is None else resid.detach().cpu(),
                                ratio=ratio, win=win, topk=topk, max_q=max_q, max_cmp=max_cmp,
                                softmax_scale=softmax_scale),
                               os.environ.get("WS", "/mnt/sfs_turbo/t00940611/deepseek-v4.1-msswift")
                               + "/experiments/cann_args.pt")
                print(f"[cann-attn] q={tuple(query.shape)} cmp={tuple(cmp_kv.shape)} "
                      f"idx={tuple(cmp_indices.shape)} cu_q={cu_q.tolist()} cu_cmp={cu_cmp.tolist()} "
                      f"resid={None if resid is None else resid.tolist()} topk={topk} "
                      f"max_q={max_q} max_cmp={max_cmp} idx_min={int(cmp_indices.min())} "
                      f"idx_max={int(cmp_indices.max())}", flush=True)
            except Exception as e:
                print(f"[cann-attn dump err] {e}", flush=True)
        md = ops.sparse_flash_mla_metadata(H, Hkv, D, **common, **md_extra)
        out, lse = ops.sparse_flash_mla(
            query, ori_kv=ori_kv, cmp_kv=cmp_kv, cmp_sparse_indices=cmp_indices,
            sinks=sinks, metadata=md, softmax_scale=softmax_scale,
            return_softmax_lse=True, **common)
        ctx.save_for_backward(query, ori_kv, cmp_kv, cmp_indices, sinks, out, lse)
        ctx.cfg = (H, Hkv, D, softmax_scale, common, md_extra)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        ops = _ops()
        query, ori_kv, cmp_kv, cmp_indices, sinks, out, lse = ctx.saved_tensors
        H, Hkv, D, sc, common, md_extra = ctx.cfg
        gmd = ops.sparse_flash_mla_grad_metadata(H, Hkv, D, **common, **md_extra)
        g = ops.sparse_flash_mla_grad(
            query, grad_out.contiguous(), out, lse, ori_kv=ori_kv, cmp_kv=cmp_kv,
            cmp_sparse_indices=cmp_indices, sinks=sinks, metadata=gmd,
            softmax_scale=sc, **common)
        return (g[0], g[1], g[2], None, g[3], None, None, None, None, None, None,
                None, None, None)


def cann_sparse_attn(query, ori_kv, cmp_kv, cmp_indices, sinks, softmax_scale,
                     ratio, win, cu_q, cu_cmp, resid, topk, max_q, max_cmp):
    return CannSparseAttnFunc.apply(query, ori_kv, cmp_kv, cmp_indices, sinks,
                                    softmax_scale, ratio, win, cu_q, cu_cmp, resid, topk,
                                    max_q, max_cmp)


def _window_common(cu_q, win):
    return dict(cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_q, cmp_ratio=1,
                ori_mask_mode=4, ori_win_left=win - 1, ori_win_right=0,
                layout_q="TND", layout_kv="TND")


def _window_md_extra(cu_q, max_q):
    return dict(batch_size=int(cu_q.numel() - 1), max_seqlen_q=max_q,
                max_seqlen_ori_kv=max_q, ori_topk=0, cmp_topk=0,
                has_ori_kv=True, has_cmp_kv=False)


class CannWindowAttnFunc(torch.autograd.Function):
    """Memory-efficient CANN window-only attention (no compression): causal sliding
    window + learnable sink on compact TND. Replaces the O(T^2) unfused gather path."""

    @staticmethod
    def forward(ctx, query, ori_kv, sinks, softmax_scale, win, cu_q, max_q):
        ops = _ops()
        H, D = query.shape[1], query.shape[2]
        common = _window_common(cu_q, win)
        md_extra = _window_md_extra(cu_q, max_q)
        md = ops.sparse_flash_mla_metadata(H, 1, D, **common, **md_extra)
        out, lse = ops.sparse_flash_mla(
            query, ori_kv=ori_kv, sinks=sinks, metadata=md,
            softmax_scale=softmax_scale, return_softmax_lse=True, **common)
        ctx.save_for_backward(query, ori_kv, sinks, out, lse)
        ctx.cfg = (H, D, softmax_scale, common, md_extra)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        ops = _ops()
        query, ori_kv, sinks, out, lse = ctx.saved_tensors
        H, D, sc, common, md_extra = ctx.cfg
        gmd = ops.sparse_flash_mla_grad_metadata(H, 1, D, **common, **md_extra)
        g = ops.sparse_flash_mla_grad(
            query, grad_out.contiguous(), out, lse, ori_kv=ori_kv,
            sinks=sinks, metadata=gmd, softmax_scale=sc, **common)
        dsink = g[3] if len(g) > 3 else g[2]
        return (g[0], g[1], dsink, None, None, None, None)


def cann_window_attn(query, ori_kv, sinks, softmax_scale, win, cu_q, max_q):
    return CannWindowAttnFunc.apply(query, ori_kv, sinks, softmax_scale, win, cu_q, max_q)