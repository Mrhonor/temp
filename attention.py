import math
from time import perf_counter
import torch
from torch import nn
import torch_npu
from torch_npu.npu import synchronize
from tqdm import trange


class Attention(nn.Module):
    def __init__(self, num_heads: int = 64, head_dim: int = 128) -> None:
        super().__init__()
        self.dim = num_heads * head_dim
        self.heads = num_heads
        self.scale = head_dim ** -.5
        self.qkv = nn.Linear(self.dim, 3 * num_heads * head_dim, bias=False)
        self.proj = nn.Linear(self.dim, self.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv.forward(x).chunk(3, 2)
        out = torch_npu.npu_fusion_attention(q, k, v, self.heads, "BSH", scale=self.scale)[0]
        return self.proj.forward(out.flatten(2))

    def calc_flops(self, seq_len: int) -> int:
        return seq_len * self.dim * (4 * seq_len + 8 * self.dim)


# class SparseMQA(nn.Module):
#     def __init__(self, num_heads: int = 64, head_dim: int = 512,
#                  index_heads: int = 2, topk: int = 512, cmp_ratio: int = 128) -> None:
#         super().__init__()
#         self.heads = num_heads
#         self.heads_index = index_heads
#         self.topk = topk
#         self.cmp_ratio = cmp_ratio
#         self.head_dim = head_dim
#         self.scale = head_dim ** -.5
#         self.ori_mask_mode = 4
#         self.cmp_mask_mode = 3
#         self.ori_win_left = 127
#         self.ori_win_right = 0
#         self.layout_q = "BSND"
#         self.layout_kv = "PA_ND"
#         self.block_size = 128
#         self.index_q = nn.Linear(num_heads * head_dim, index_heads * head_dim, bias=False)
#         self.index_k = nn.Linear(num_heads * head_dim, head_dim, bias=False)
#         self.index_w = nn.Linear(num_heads * head_dim, index_heads, bias=False)
#         self.qkv = nn.Linear(num_heads * head_dim, num_heads * head_dim + self.head_dim, bias=False)
#         self.proj = nn.Linear(num_heads * head_dim, num_heads * head_dim, bias=False)
#         self._validate_config()

#     def _validate_config(self) -> None:
#         if self.heads != 64 or self.head_dim != 512:
#             raise ValueError("sparse_attn_sharedkv requires heads=64 and head_dim=512")
#         if self.cmp_ratio not in (4, 128):
#             raise ValueError("sparse_attn_sharedkv requires cmp_ratio 4 or 128")
#         if self.topk not in (512, 1024):
#             raise ValueError("sparse_attn_sharedkv requires topk 512 or 1024")
#         if self.layout_kv != "PA_ND":
#             raise ValueError("sparse_attn_sharedkv requires layout_kv='PA_ND'")
#         if self.block_size % 16 != 0 or self.block_size > 1024:
#             raise ValueError("block_size must be a multiple of 16 and <= 1024")

#     def _indexer(self, x: torch.Tensor, x_cmp: torch.Tensor) -> torch.Tensor:
#         q = self.index_q.forward(x).unflatten(2, (self.heads_index, -1))
#         k = self.index_k.forward(x_cmp).unsqueeze(2)
#         w = self.index_w.forward(x)
#         topk = torch_npu.npu_lightning_indexer(q, k, w, sparse_count=self.topk)
#         if isinstance(topk, (tuple, list)):
#             topk = topk[0]
#         return topk.to(torch.int32)

#     # def _indexer_fallback(self, x: torch.Tensor) -> torch.Tensor:
#     #     q = self.index_q.forward(x).unflatten(2, (self.heads_index, -1)).transpose(1, 2)
#     #     k = self.index_k.forward(x).unsqueeze(1).mT
#     #     w = self.index_w.forward(x).unsqueeze(3)
#     #     x = (q @ k).relu().movedim(1, 3) @ w
#     #     topk = x.topk(self.topk, sorted=False).indices.int()
#     #     return topk

#     def _make_pa(self, logical_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
#         B, S, n2, head_dim = logical_kv.shape
#         block_size = self.block_size
#         max_blk = (S + block_size - 1) // block_size
#         pa = logical_kv.new_zeros(max_blk * B, block_size, n2, head_dim)
#         bt = torch.full((B, max_blk), -1, dtype=torch.int32, device=logical_kv.device)
#         blk = 0
#         for b in range(B):
#             nb = (S + block_size - 1) // block_size
#             padded = logical_kv.new_zeros(nb * block_size, n2, head_dim)
#             padded[:S] = logical_kv[b]
#             pa[blk:blk + nb] = padded.view(nb, block_size, n2, head_dim)
#             bt[b, :nb] = torch.arange(blk, blk + nb, dtype=torch.int32, device=logical_kv.device)
#             blk += nb
#         return pa.contiguous(), bt.contiguous()

#     def _build_metadata(self, q: torch.Tensor, S_kv: int, has_cmp_kv: bool):
#         B, S, _, head_dim = q.shape
#         cu_Ss_q = torch.arange(
#             0,
#             (B + 1) * S,
#             step=S,
#             dtype=torch.int32,
#             device=q.device
#         )
#         seqused_kv = torch.full((B,), S_kv, dtype=torch.int32, device=q.device)
#         metadata = torch.ops.custom.npu_sparse_attn_sharedkv_metadata(
#             num_heads_q=self.heads,
#             num_heads_kv=1,
#             head_dim=head_dim,
#             cu_Ss_q=cu_Ss_q,
#             seqused_kv=seqused_kv,
#             batch_size=B,
#             max_S_q=S,
#             max_S_kv=S_kv,
#             cmp_topk=self.topk,
#             cmp_ratio=self.cmp_ratio,
#             ori_mask_mode=self.ori_mask_mode,
#             cmp_mask_mode=self.cmp_mask_mode,
#             ori_win_left=self.ori_win_left,
#             ori_win_right=self.ori_win_right,
#             layout_q=self.layout_q,
#             layout_kv=self.layout_kv,
#             has_ori_kv=S_kv > 0,
#             has_cmp_kv=has_cmp_kv,
#             device=str(q.device)
#         )
#         return metadata, seqused_kv

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         _, S, _ = x.shape
#         cmp_len = S // self.cmp_ratio
#         x_cmp = x[:, :cmp_len * self.cmp_ratio:self.cmp_ratio].contiguous()
#         topk = self._indexer(x, x_cmp)
#         qkv = self.qkv.forward(x)
#         q, kv = qkv.split([self.heads * self.head_dim, self.head_dim], dim=2)
#         q = q.unflatten(2, (self.heads, self.head_dim))
#         kv = kv.unsqueeze(2)
#         ori_kv = kv
#         cmp_kv = kv[:, :cmp_len * self.cmp_ratio:self.cmp_ratio].contiguous()
#         ori_pa, ori_bt = self._make_pa(ori_kv)
#         cmp_pa, cmp_bt = self._make_pa(cmp_kv)
#         metadata, seqused_kv = self._build_metadata(q, S, cmp_len > 0)
#         sinks = torch.zeros(self.heads, dtype=torch.float32, device=x.device)
#         out = torch.ops.custom.npu_sparse_attn_sharedkv(
#             q,
#             ori_kv=ori_pa,
#             cmp_kv=cmp_pa,
#             cmp_sparse_indices=topk,
#             ori_block_table=ori_bt,
#             cmp_block_table=cmp_bt,
#             seqused_kv=seqused_kv,
#             sinks=sinks,
#             metadata=metadata,
#             softmax_scale=self.scale,
#             cmp_ratio=self.cmp_ratio,
#             ori_mask_mode=self.ori_mask_mode,
#             cmp_mask_mode=self.cmp_mask_mode,
#             ori_win_left=self.ori_win_left,
#             ori_win_right=self.ori_win_right,
#             layout_q=self.layout_q,
#             layout_kv=self.layout_kv
#         )
#         if isinstance(out, (tuple, list)):
#             out = out[0]
#         return self.proj.forward(out.flatten(2))


class SparseAttention(Attention):
    def __init__(self, num_heads: int = 64, head_dim: int = 128, index_heads: int = 2) -> None:
        super().__init__(num_heads, head_dim)
        self.index_q = nn.Linear(self.dim, index_heads * head_dim, bias=False)
        self.index_k = nn.Linear(self.dim, head_dim, bias=False)
        self.index_w = nn.Linear(self.dim, index_heads, bias=False)
        self.index_heads = index_heads

    # def _indexer(self, x: torch.Tensor, topk: int, block_q: int = 1, block_kv: int = 128) -> torch.Tensor:
    #     B, S, _ = x.shape
    #     x_cmp_q = x if block_q == 1 else x.unflatten(1, (-1, block_q)).mean(2)
    #     q = self.index_q.forward(x_cmp_q).unflatten(2, (self.index_heads, -1))
    #     x_cmp_kv = x.unflatten(1, (-1, block_kv)).mean(2)
    #     k = self.index_k.forward(x_cmp_kv).unsqueeze(2)
    #     w = self.index_w.forward(x_cmp_q)
    #     top = torch_npu.npu_lightning_indexer(q, k, w, sparse_count=topk // block_kv)[0].squeeze(2)
    #     mask = torch.zeros(B, S // block_q, S // block_kv, dtype=torch.int8, device=x.device)
    #     return mask.scatter_(2, top, 1).unsqueeze_(1).expand(-1, self.heads, -1, -1)

    def _indexer_fallback(self, x: torch.Tensor, topk: int, block_q: int = 1, block_kv: int = 128) -> torch.Tensor:
        B, S, _ = x.shape
        x_cmp_q = x if block_q == 1 else x.unflatten(1, (-1, block_q)).mean(2)
        x_cmp_kv = x.unflatten(1, (-1, block_kv)).mean(2)
        q = self.index_q.forward(x_cmp_q).unflatten(2, (self.index_heads, -1)).transpose(1, 2)
        k = self.index_k.forward(x_cmp_kv).unsqueeze(1).mT
        w = self.index_w.forward(x_cmp_q).unsqueeze(3)
        x = ((q @ k).relu().movedim(1, 3) @ w).squeeze(3)
        top = x.topk(topk // block_kv, sorted=False).indices.unsqueeze(1)
        mask = torch.zeros(B, 1, S // block_q, S // block_kv, dtype=torch.int8, device=x.device)
        return mask.scatter_(3, top, 1).expand(-1, self.heads, -1, -1)

    def forward(self, x: torch.Tensor, topk: int, block_q: int = 1, block_kv: int = 128) -> torch.Tensor:
        mask = self._indexer_fallback(x, topk, block_q, block_kv)
        q, k, v = self.qkv.forward(x).unflatten(2, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        # print("enter")
        # exit(0)
        # out = torch_npu.npu_block_sparse_attention(
        out = torch_npu.ops.ascend_ops.npu_block_sparse_attention(
            q, k, v, mask, [block_q, block_kv],
            q_input_layout="BNSD", kv_input_layout="BNSD",
            num_key_value_heads=self.heads, scale_value=self.scale, inner_precise=0
        )[0]
        return self.proj.forward(out.transpose(1, 2).flatten(2))

    def calc_flops(self, seq_len: int, topk: int, block_q: int = 1, block_kv: int = 128) -> int:
        index_dim = self.dim // self.heads * self.index_heads
        flops_proj = 2 * seq_len * self.dim * (index_dim + self.dim // self.heads + self.heads)
        flops_idx = 2 * (seq_len // block_q) * (seq_len // block_kv) * index_dim
        flops_attn = seq_len * self.dim * (4 * topk + 8 * self.dim)
        return flops_proj + flops_idx + flops_attn


if __name__ == "__main__":
    @torch.inference_mode()
    def benchmark_module(module: Attention, x: torch.Tensor, *args, **kwargs) \
        -> tuple[torch.Tensor, float, int]:
        flops = module.calc_flops(x.shape[1], *args, **kwargs)
        n_loop = min(max(round(1e14 / flops), 5), 10000)
        time = perf_counter()
        for _ in trange(n_loop, leave=False):
            y = module.forward(x, *args, **kwargs)
            synchronize()
        time = (perf_counter() - time) / n_loop * 1000
        return y, time, flops

    INDEX_HEADS = 2
    HEAD_DIM = 128
    BLOCK_KV = 256
    torch.set_default_device("npu:0")
    torch.set_default_dtype(torch.bfloat16)
    file = open("benchmark_attention.txt", "w")

    for NUM_HEADS in 4, 8, 16, 32, 64:
        attn = Attention(NUM_HEADS, HEAD_DIM).requires_grad_(False)
        sparse_attn = SparseAttention(NUM_HEADS, HEAD_DIM, INDEX_HEADS).requires_grad_(False)
        sparse_attn.load_state_dict(attn.state_dict(), False)
        for SEQ_LEN in 1024, 2048, 4096, 8192, 16384, 65536, 131072, 262144, 524288, 1048576:
            x = torch.randn(1, SEQ_LEN, NUM_HEADS * HEAD_DIM)
            print(f'\nSEQ_LEN={SEQ_LEN} DIM={NUM_HEADS * HEAD_DIM}', file=file, flush=True)
            y, full_time, full_flops = benchmark_module(attn, x)
            print(f"Full attention: {full_time:.2f} ms, {full_flops:.3e} FLOPS", file=file, flush=True)
            for TOPK in [2 ** i for i in range(8, int(math.log2(SEQ_LEN)) + 1)]:
                for BLOCK_Q in 16, 32, 64, 128, 256:
                    z, time, flops = benchmark_module(sparse_attn, x, TOPK, BLOCK_Q, BLOCK_KV)
                    print(f"Sparse TOPK={TOPK} BLOCK_Q={BLOCK_Q} BLOCK_KV={BLOCK_KV}: {time:.2f} ms, "
                          f"acceleration: {full_time / time:.2f}x (in theory: {full_flops / flops:.2f}x)",
                          file=file, flush=True)
            diff = (y - z).abs()
            print(f'Full attention mean error: {diff.mean().item():.3e}, max error: {diff.max().item():.3e}',
                  file=file, flush=True)