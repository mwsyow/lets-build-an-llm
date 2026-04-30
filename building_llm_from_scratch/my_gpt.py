from enum import StrEnum

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


class ModelType(StrEnum):
    SMALL = "gpt2-small (124M)"
    MEDIUM = "gpt2-medium (355M)"
    LARGE = "gpt2-large (774M)"
    XL = "gpt2-xl (1558M)"


class MultiHeadAttention(nn.Module):
    def __init__(
        self, in_dim, out_dim, context_length, num_heads, qkv_bias=False, dropout=0.5
    ):
        super().__init__()
        assert (out_dim % num_heads) == 0, (
            "size out_dim should be divisible by num_heads"
        )
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.out_dim = out_dim

        self.W_q = nn.Linear(in_features=in_dim, out_features=out_dim, bias=qkv_bias)
        self.W_k = nn.Linear(in_features=in_dim, out_features=out_dim, bias=qkv_bias)
        self.W_v = nn.Linear(in_features=in_dim, out_features=out_dim, bias=qkv_bias)

        self.dropout = nn.Dropout(p=dropout)

        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

        self.out_proj = nn.Linear(
            in_features=out_dim, out_features=out_dim
        )  # TODO why do we need this?

    def forward(self, x: torch.Tensor):
        b, num_tokens, in_dim = x.shape
        queries: torch.Tensor = self.W_q(x)
        keys: torch.Tensor = self.W_k(x)
        values: torch.Tensor = self.W_v(x)

        # queries now have (batch_size, num_tokens, out_dim) dimension, but we want to transform it to (batch_size, num_tokens, num_heads, head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # since now we want to calculate attention scores we want the dimension to be (batch_size, num_heads, num_tokens, head_dim) x (batch_size, num_heads, head_dim, num_tokens) -> (batch_size, num_heads, num_tokens, num_tokens)
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # calculate attention scores
        att_scores = queries @ keys.transpose(2, 3)

        # need to slice up to num_tokens because num_tokens might be less than context_length
        att_scores = att_scores.masked_fill(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )

        att_weights = torch.softmax(att_scores / self.head_dim**0.5, dim=-1)

        att_weights: torch.Tensor = self.dropout(att_weights)

        # att_weights has (batch_size, num_heads, num_tokens, num_tokens) and values has (batch_size, num_heads, num_tokens, head_dim) and we want (batch_size, num_tokens, num_heads, head_dim)
        context_vector = (att_weights @ values).transpose(1, 2)

        # We want the context vector to have dimension of (batch_size, num_tokens, out_dim) == (batch_size, num_tokens, num_heads * head_dim)
        # https://stackoverflow.com/questions/48915810/what-does-contiguous-do-in-pytorch
        # use reshape to automatically use .view() if tensor is contiguous -> no copy, but do a copy if tensor is not contiguous -> similar to .contiguous().view()
        context_vector = context_vector.reshape(b, num_tokens, self.out_dim)

        # add additional linear projection
        context_vector = self.out_proj(context_vector)
        return context_vector


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor):
        # x -> (batch_size, n_token, emb_dim)
        feat_means = x.mean(
            dim=-1,
            keepdim=True,  # To makesure no dimension mismatch
        )  # feat_means -> (batch_size, n_token, 1)
        feat_vars = x.var(
            dim=-1,
            keepdim=True,
            unbiased=False,  # use unbiased=False to ensure compatibility with GPT2 implementation
        )  # feat_means -> (batch_size, n_token, 1)
        norm_x = (x - feat_means) / torch.sqrt(feat_vars + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return (
            0.5
            * x
            * (1 + torch.tanh((2 / torch.pi) ** 0.5 * (x + 0.044715 * torch.pow(x, 3))))
        )


class FeedForward(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(
                in_features=emb_dim, out_features=4 * emb_dim
            ),  # (batch_size, n_token, emb_dim) -> (batch_size, n_token, 4 * emb_dim)
            GELU(),  # (batch_size, n_token, 4 * emb_dim) -> (batch_size, n_token, 4 * emb_dim)
            nn.Linear(
                in_features=4 * emb_dim, out_features=emb_dim
            ),  # (batch_size, n_token, 4 * emb_dim) -> (batch_size, n_token, emb_dim)
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, context_length, emb_dim, n_heads, drop_rate, qkv_bias):
        super().__init__()
        self.att_layer = nn.Sequential(
            LayerNorm(emb_dim),
            MultiHeadAttention(
                emb_dim, emb_dim, context_length, n_heads, qkv_bias, drop_rate
            ),
            nn.Dropout(drop_rate),
        )
        self.ff_layer = nn.Sequential(
            LayerNorm(emb_dim), FeedForward(emb_dim), nn.Dropout(drop_rate)
        )

    def forward(self, x):
        att_layer_output = self.att_layer(x)
        x = x + att_layer_output  # shortcut connection
        ff_layer_output = self.ff_layer(x)
        x = x + ff_layer_output  # shortcut connection
        return x


class GPTModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        emb_dim: int,
        n_heads: int,
        n_layers: int,
        drop_rate: int,
        qkv_bias: bool,
    ):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, emb_dim)
        self.pos_embed = nn.Embedding(context_length, emb_dim)
        self.dropout_embed = nn.Dropout(drop_rate)

        self.trf_blocks = nn.Sequential(
            *[
                TransformerBlock(context_length, emb_dim, n_heads, drop_rate, qkv_bias)
                for _ in range(n_layers)
            ]
        )

        self.final_layernorm = LayerNorm(emb_dim)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward(self, in_idx):
        b, n_token = in_idx.shape
        tok_embed = self.token_embed(in_idx)
        pos_embed = self.pos_embed(torch.arange(n_token, device=in_idx.device))
        x = tok_embed + pos_embed
        x = self.dropout_embed(x)
        x = self.trf_blocks(x)
        x = self.final_layernorm(x)
        logit = self.out_head(x)
        return logit


def cfg_builder(gpt_model: ModelType, **kwargs) -> dict:
    cfg = {
        "vocab_size": 50257,  # Vocabulary size
        "context_length": 1024,  # Context length
        "emb_dim": 768,  # Embedding dimension
        "n_heads": 12,  # Number of attention heads
        "n_layers": 12,  # Number of layers
        "drop_rate": 0.0,  # Dropout rate
        "qkv_bias": True,  # Query-Key-Value bias
    }

    model_configs = {
        ModelType.SMALL: {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        ModelType.MEDIUM: {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
        ModelType.LARGE: {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
        ModelType.XL: {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
    }

    cfg.update(model_configs[gpt_model])
    cfg.update(kwargs)
    return cfg


def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch: left {left.shape} != right {right.shape}")
    return nn.Parameter(torch.tensor(right))


def load_weights_into_gpt(gpt: GPTModel, params: dict):
    gpt.token_embed.weight = assign(gpt.token_embed.weight, params["wte"])
    gpt.pos_embed.weight = assign(gpt.pos_embed.weight, params["wpe"])

    for i in range(len(gpt.trf_blocks)):
        # ===================================
        # ===========LAYER NORM 1============
        # ===================================
        gpt.trf_blocks[i].att_layer[0].scale = assign(
            gpt.trf_blocks[i].att_layer[0].scale, params["blocks"][i]["ln_1"]["g"]
        )
        gpt.trf_blocks[i].att_layer[0].shift = assign(
            gpt.trf_blocks[i].att_layer[0].shift, params["blocks"][i]["ln_1"]["b"]
        )

        # ===================================
        # ========ATTENTION MODULE===========
        # ===================================
        q_w, k_w, v_w = np.split(
            (params["blocks"][i]["attn"]["c_attn"])["w"], 3, axis=-1
        )  # weight is shaped (768, 3 * 768) -> split into a tuple of (768, 768), (768, 768), (768, 768)
        gpt.trf_blocks[i].att_layer[1].W_q.weight = assign(
            gpt.trf_blocks[i].att_layer[1].W_q.weight, q_w.T
        )
        gpt.trf_blocks[i].att_layer[1].W_k.weight = assign(
            gpt.trf_blocks[i].att_layer[1].W_k.weight, k_w.T
        )
        gpt.trf_blocks[i].att_layer[1].W_v.weight = assign(
            gpt.trf_blocks[i].att_layer[1].W_v.weight, v_w.T
        )
        q_b, k_b, v_b = np.split(
            (params["blocks"][i]["attn"]["c_attn"])["b"], 3, axis=-1
        )  # bias is shaped (3 * 768) -> split into a tuple of (768), (768), (768)
        gpt.trf_blocks[i].att_layer[1].W_q.bias = assign(
            gpt.trf_blocks[i].att_layer[1].W_q.bias, q_b
        )
        gpt.trf_blocks[i].att_layer[1].W_k.bias = assign(
            gpt.trf_blocks[i].att_layer[1].W_k.bias, k_b
        )
        gpt.trf_blocks[i].att_layer[1].W_v.bias = assign(
            gpt.trf_blocks[i].att_layer[1].W_v.bias, v_b
        )

        gpt.trf_blocks[i].att_layer[1].out_proj.weight = assign(
            gpt.trf_blocks[i].att_layer[1].out_proj.weight,
            params["blocks"][i]["attn"]["c_proj"]["w"].T,
        )
        gpt.trf_blocks[i].att_layer[1].out_proj.bias = assign(
            gpt.trf_blocks[i].att_layer[1].out_proj.bias,
            params["blocks"][i]["attn"]["c_proj"]["b"],
        )

        # ===================================
        # ===========LAYER NORM 2============
        # ===================================
        gpt.trf_blocks[i].ff_layer[0].scale = assign(
            gpt.trf_blocks[i].ff_layer[0].scale, params["blocks"][i]["ln_2"]["g"]
        )
        gpt.trf_blocks[i].ff_layer[0].shift = assign(
            gpt.trf_blocks[i].ff_layer[0].shift, params["blocks"][i]["ln_2"]["b"]
        )

        # ===================================
        # ===========FEED FORWARD============
        # ===================================
        gpt.trf_blocks[i].ff_layer[1].layers[0].weight = assign(
            gpt.trf_blocks[i].ff_layer[1].layers[0].weight,
            params["blocks"][i]["mlp"]["c_fc"]["w"].T,
        )
        gpt.trf_blocks[i].ff_layer[1].layers[0].bias = assign(
            gpt.trf_blocks[i].ff_layer[1].layers[0].bias,
            params["blocks"][i]["mlp"]["c_fc"]["b"],
        )
        gpt.trf_blocks[i].ff_layer[1].layers[2].weight = assign(
            gpt.trf_blocks[i].ff_layer[1].layers[2].weight,
            params["blocks"][i]["mlp"]["c_proj"]["w"].T,
        )
        gpt.trf_blocks[i].ff_layer[1].layers[2].bias = assign(
            gpt.trf_blocks[i].ff_layer[1].layers[2].bias,
            params["blocks"][i]["mlp"]["c_proj"]["b"],
        )

    gpt.final_layernorm.scale = assign(gpt.final_layernorm.scale, params["g"])
    gpt.final_layernorm.shift = assign(gpt.final_layernorm.shift, params["b"])
    gpt.out_head.weight = assign(
        gpt.out_head.weight, params["wte"]
    )  # gpt2 use weight tying, reuse weight from token embed for the final layer


def calc_loss_batch(
    input_batch: torch.Tensor, target_batch: torch.Tensor, model: nn.Module, device: str
):
    input = input_batch.to(
        device
    )  # input_batch and target_batch has shape (batch_size, n_token)
    target = target_batch.to(device)
    logits = model(input)  # (batch_size, n_tokens, vocab_size)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten())
    return loss


def calc_loss_loader(
    dataloader: DataLoader, model: nn.Module, device: str, num_batches=None
):
    if len(dataloader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(dataloader)
    else:
        num_batches = min(num_batches, len(dataloader))

    avg_loss = 0.0
    for i, (input, target) in enumerate(dataloader):
        if i >= num_batches:
            break
        loss = calc_loss_batch(input, target, model, device)
        avg_loss += loss.item()

    return avg_loss / num_batches
