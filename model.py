import torch
from torch import nn
import torch.nn.functional as F
from minbpe.minbpe import RegexTokenizer
from typing import Tuple


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, d_k: int, d_v: int, h: int, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.h = h
        self.scale = d_k ** -0.5

        self.q_proj = nn.Linear(d_model, h * d_k)
        self.k_proj = nn.Linear(d_model, h * d_k)
        self.v_proj = nn.Linear(d_model, h * d_v)

        self.output_layer = nn.Linear(h * d_v, d_model)

        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        k_shape = torch.Size((*q.shape[:-1], self.h, self.d_k))
        v_shape = torch.Size((*v.shape[:-1], self.h, self.d_v))

        q = q.view(k_shape).transpose(-2, -3) # (B, H, T, d_k)
        k = k.view(k_shape).transpose(-2, -3) # (B, H, T, d_k)
        v = v.view(v_shape).transpose(-2, -3) # (B, H, T, d_v)

        T = q.size(-2)

        if self.flash:
            x = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask = torch.triu(torch.ones(T, T, device=q.device), diagonal=1).bool()
            x = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            x = x.masked_fill(mask.unsqueeze(0).unsqueeze(0), -torch.inf).softmax(dim=-1)
            x = torch.matmul(x, v)

        x = x.transpose(-2, -3).contiguous() # (B, T, H, d_v)
        x = x.view(*v_shape[:-2], self.h * self.d_v) # (B, T, h * d_v)
        return self.output_layer(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, h: int, dropout: float = 0.2, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        
        d_k = d_model // h

        self.attn = MultiHeadAttention(d_model, d_k, d_k, h)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout1(self.norm1(self.attn(x, x, x)))
        x = x + self.feed_forward(self.norm2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, h: int, num_blocks: int, dropout: float = 0.2, max_len: int = 2000, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_len = max_len
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.transformer = nn.Sequential(*[TransformerBlock(d_model, d_ff, h, dropout) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.max_len:
            x = x[:, :-self.max_len]
        positions = torch.arange(0, x.size(1), device=x.device)
        x = x + self.pos_emb(positions).unsqueeze(0)
        return self.transformer(x)


class PicoGPT(nn.Module):
    def __init__(self, tokenizer: RegexTokenizer, vocab_size: int, d_model: int, d_ff: int, n_heads: int, num_blocks: int, max_len: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.tokenizer = tokenizer

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.transformer = Transformer(d_model, d_ff, n_heads, num_blocks, dropout, max_len=max_len)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return self.head(self.transformer(self.embedding(x)))

    def sample(self, n, prompt="", temperature=0.8, top_p=0.9):
        self.eval()
        seq = "<|endoftext|>" if prompt == "" else prompt
        print(prompt, end="")

        for _ in range(n):
            with torch.no_grad():
                encoded = torch.tensor(self.tokenizer.encode(seq, allowed_special="all"), dtype=torch.long, device=next(self.parameters()).device)
                out = self(encoded.unsqueeze(0))[0, -1]

            prob = F.softmax(out / temperature, dim=0)
            sorted_prob, sorted_idx = torch.sort(prob, descending=True)
            cum_sum = torch.cumsum(sorted_prob, dim=0)
            cutoff = cum_sum > top_p
            cutoff[0] = False
            sorted_prob[cutoff] = 0.0
            prob = sorted_prob / sorted_prob.sum()

            idx = torch.multinomial(prob, 1)
            idx = sorted_idx[idx].item()
            ch = self.tokenizer.decode([idx])
            if ch == "<|endoftext|>": break
            print(ch, end="")
            seq += ch

        print()


def load_tokenizer(path: str) -> Tuple[RegexTokenizer, int]:
    tokenizer = RegexTokenizer()
    tokenizer.load(path)
    vocab_len = len(tokenizer.merges) + 256

    special_tokens = {"<|endoftext|>": vocab_len}
    vocab_len += len(special_tokens)
    tokenizer.register_special_tokens(special_tokens)

    assert tokenizer.decode(tokenizer.encode("Hello world!")) == "Hello world!"
    return (tokenizer, vocab_len)
