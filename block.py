import math
from time import perf_counter
import torch
from torch import nn
from torch_npu.npu import synchronize
from tqdm import trange

from attention import Attention, SparseAttention


class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2.forward(self.fc1.forward(x).relu())

    def calc_flops(self, seq_len: int) -> int:
        return 4 * seq_len * self.fc1.in_features * self.fc1.out_features


class Block(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, index_heads: int = 0):
        super().__init__()
        self.norm1 = nn.LayerNorm(num_heads * head_dim)
        if index_heads: self.attn = SparseAttention(num_heads, head_dim, index_heads)
        else: self.attn = Attention(num_heads, head_dim)
        self.norm2 = nn.LayerNorm(num_heads * head_dim)
        self.mlp = MLP(num_heads * head_dim)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), *args, **kwargs)
        x = x + self.mlp(self.norm2(x))
        return x

    def calc_flops(self, seq_len: int, *args, **kwargs) -> int:
        return self.attn.calc_flops(seq_len, *args, **kwargs) + self.mlp.calc_flops(seq_len)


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
    HEAD_DIM = 64
    BLOCK_KV = 64
    torch.set_default_device("npu:0")
    torch.set_default_dtype(torch.bfloat16)
    file = open("benchmark_block_new.txt", "w")

    for NUM_HEADS in 6,:#4, 8, 16, 32, 64:
        block = Block(NUM_HEADS, HEAD_DIM).requires_grad_(False)
        sparse_block = Block(NUM_HEADS, HEAD_DIM, INDEX_HEADS).requires_grad_(False)
        sparse_block.load_state_dict(block.state_dict(), False)
        for SEQ_LEN in 768 * 4, 768 * 8, 768 * 16, 768 * 32:#1024, 2048, 4096, 8192, 16384, 65536, 131072, 262144, 524288, 1048576:
            x = torch.randn(1, SEQ_LEN, NUM_HEADS * HEAD_DIM)
            print(f'\nSEQ_LEN={SEQ_LEN} DIM={NUM_HEADS * HEAD_DIM}', file=file, flush=True)
            y, full_time, full_flops = benchmark_module(block, x)
            print(f"Full attention: {full_time:.2f} ms, {full_flops:.3e} FLOPS", file=file, flush=True)
            for TOPK in [2 ** i for i in range(8, int(math.log2(SEQ_LEN)) + 1)]:
                for BLOCK_Q in 64,:#16, 32, 64, 128, 256:
                    z, time, flops = benchmark_module(sparse_block, x, TOPK, BLOCK_Q, BLOCK_KV)
                    print(f"Sparse TOPK={TOPK} BLOCK_Q={BLOCK_Q} BLOCK_KV={BLOCK_KV}: {time:.2f} ms, "
                          f"acceleration: {full_time / time:.2f}x (in theory: {full_flops / flops:.2f}x)",
                          file=file, flush=True)
            diff = (y - z).abs()
            print(f'Full attention mean error: {diff.mean().item():.3e}, max error: {diff.max().item():.3e}',
                  file=file, flush=True)