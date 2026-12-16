import math
import torch

from specdec_py.triton_kernels.fused_paged_attn_dequant import (
    paged_attn_dequant,
    quantize_kv_int4,
    quantize_kv_int8,
)
from specdec_py.triton_kernels.fused_w4a16_gemv import quantize_w4, w4a16_gemv


def _fp32_paged_ref(q, k_full, v_full, block_tables, seq_lens):
    batch, num_q_heads, head_dim = q.shape
    _, num_kv_heads, block_size, _ = k_full.shape
    gqa = num_q_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    outs = []
    for b in range(batch):
        slen = int(seq_lens[b].item())
        nblks = (slen + block_size - 1) // block_size
        blks = block_tables[b, :nblks].long()
        ks = k_full[blks].permute(1, 0, 2, 3).reshape(num_kv_heads, nblks * block_size, head_dim)[:, :slen]
        vs = v_full[blks].permute(1, 0, 2, 3).reshape(num_kv_heads, nblks * block_size, head_dim)[:, :slen]
        if gqa > 1:
            ks = ks.repeat_interleave(gqa, dim=0)
            vs = vs.repeat_interleave(gqa, dim=0)
        scores = torch.bmm(q[b].unsqueeze(1), ks.transpose(1, 2)).squeeze(1) * scale
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.bmm(probs.unsqueeze(1), vs).squeeze(1))
    return torch.stack(outs, dim=0)


def test_paged_attention_int8_and_int4_parity():
    torch.manual_seed(7)
    for head_dim in (64, 128):
        batch, num_kv_heads, num_q_heads = 2, 2, 8
        block_size, num_blocks = 16, 8
        q = torch.randn(batch, num_q_heads, head_dim, dtype=torch.float32) * 0.5
        k_full = torch.randn(num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.float32) * 0.5
        v_full = torch.randn(num_blocks, num_kv_heads, block_size, head_dim, dtype=torch.float32) * 0.5
        block_tables = torch.tensor([[5, 1, 7], [2, 6, 0]], dtype=torch.int32)
        seq_lens = torch.tensor([37, 19], dtype=torch.int32)

        ref = _fp32_paged_ref(q, k_full, v_full, block_tables, seq_lens)

        k_i8, ks_i8 = quantize_kv_int8(k_full, group_size=16)
        v_i8, vs_i8 = quantize_kv_int8(v_full, group_size=16)
        out_i8 = paged_attn_dequant(
            q, k_i8, v_i8, ks_i8, None, vs_i8, None, block_tables, seq_lens, dtype="int8"
        )
        assert torch.max(torch.abs(out_i8 - ref)).item() < 0.015

        k_i4, ks_i4, kz_i4 = quantize_kv_int4(k_full, group_size=16)
        v_i4, vs_i4, vz_i4 = quantize_kv_int4(v_full, group_size=16)
        out_i4 = paged_attn_dequant(
            q, k_i4, v_i4, ks_i4, kz_i4, vs_i4, vz_i4, block_tables, seq_lens, dtype="int4"
        )
        assert torch.max(torch.abs(out_i4 - ref)).item() < 0.08


def test_w4a16_gemv_parity():
    torch.manual_seed(11)
    n, k = 64, 256
    w = torch.randn(n, k, dtype=torch.float32) * 0.4
    x = torch.randn(k, dtype=torch.float32) * 0.6
    packed_w, scales, zeros = quantize_w4(w, group_size=128)
    y = w4a16_gemv(x, packed_w, scales, zeros, group_size=128)

    shifts = torch.arange(8, dtype=torch.int64) * 4
    w_u32 = packed_w.to(torch.int64) & 0xFFFFFFFF
    w_dq = (
        (((w_u32.unsqueeze(-1) >> shifts) & 0x0F).float().reshape(n, k // 128, 128))
        * scales.float().unsqueeze(-1)
        + zeros.float().unsqueeze(-1)
    ).reshape(n, k)
    y_dequant = torch.matmul(w_dq, x)
    assert torch.max(torch.abs(y - y_dequant)).item() < 1e-4

    y_fp32 = torch.matmul(w, x)
    rel_err = torch.norm(y - y_fp32) / torch.norm(y_fp32)
    assert rel_err.item() < 0.12
