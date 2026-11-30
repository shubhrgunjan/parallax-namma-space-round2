"""
Minimal stand-in for the flash-attn varlen API on top of torch SDPA.

TRELLIS.2's sparse transformers call flash_attn.flash_attn_varlen_* for variable-length sequences. flash-attn has
no prebuilt wheel for aarch64 / sm_110 (Jetson AGX Thor) and takes hours to compile, so this packs the sequences
into a padded batch and runs torch's scaled_dot_product_attention with a key-padding mask. Put this directory on
PYTHONPATH only for the generation step; it is not a general flash-attn replacement.
"""

import torch
import torch.nn.functional as F

__version__ = "0.0-sdpa-shim"


def _pack(x, cu, max_len):
    """[T, H, C] + cu_seqlens -> [B, H, L, C] padded, plus [B, L] validity mask and the scatter index."""
    cu = cu.long()
    lens = cu[1:] - cu[:-1]
    B = len(lens)
    pos = torch.arange(max_len, device=x.device)
    valid = pos[None, :] < lens[:, None]                       # [B, L]
    idx = (cu[:-1, None] + pos[None, :])[valid]                # flat token index for each valid slot
    out = x.new_zeros(B, max_len, *x.shape[1:])
    out[valid] = x[idx]
    return out.transpose(1, 2), valid                          # [B, H, L, C]


def _attend(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale=None, causal=False):
    qp, qvalid = _pack(q, cu_q, int(max_q))
    kp, kvalid = _pack(k, cu_k, int(max_k))
    vp, _ = _pack(v, cu_k, int(max_k))
    mask = kvalid[:, None, None, :]                            # attend only to real keys
    out = []
    # Chunk the batch so the attention matrix stays bounded for many long sequences
    step = max(1, int(2 ** 28 // max(1, qp.shape[1] * qp.shape[2] * kp.shape[2])))
    for i in range(0, qp.shape[0], step):
        out.append(F.scaled_dot_product_attention(qp[i:i + step], kp[i:i + step], vp[i:i + step],
                                                  attn_mask=mask[i:i + step], scale=softmax_scale,
                                                  is_causal=causal and max_q == max_k))
    o = torch.cat(out).transpose(1, 2)                         # [B, L, H, C]
    return o[qvalid]                                           # [T_Q, H, C]


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                           dropout_p=0.0, softmax_scale=None, causal=False, **_):
    return _attend(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                                    dropout_p=0.0, softmax_scale=None, causal=False, **_):
    k, v = kv.unbind(dim=1)
    return _attend(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0, softmax_scale=None,
                                     causal=False, **_):
    q, k, v = qkv.unbind(dim=1)
    return _attend(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, softmax_scale, causal)


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    """Dense [B, L, H, C] attention."""
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                       scale=softmax_scale, is_causal=causal)
    return o.transpose(1, 2)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    q, k, v = qkv.unbind(dim=2)
    return flash_attn_func(q, k, v, dropout_p, softmax_scale, causal)
