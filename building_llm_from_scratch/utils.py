import matplotlib.pyplot as plt
import torch
from torch import nn

from building_llm_from_scratch.my_gpt import GPTModel


def generate_text(
    idx: torch.Tensor, model: nn.Module, max_new_token: int, context_size: int
):
    model.eval()
    for _ in range(max_new_token):
        idx_cond = idx[
            :, -context_size:
        ]  # only allow max context_size number of tokens as input
        with torch.no_grad():
            logits: torch.Tensor = model(idx_cond)  # (batch_size, n_token, vocab_size)
        new_tok_logits = logits[
            :, -1, :
        ]  # take the logits of the last token of each batch -> (batch_size, vocab_size)
        new_tok = torch.argmax(new_tok_logits, dim=-1, keepdim=True)  # (batch_size, 1)
        idx = torch.cat([idx, new_tok], dim=-1)  # (batch_size, n_token + 1)
    return idx


def generate(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.0,
    top_k: int = 0,
    eos_id=None,
):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]  # (batch_size, n_token)
        with torch.no_grad():
            logits = model(idx_cond)  # (batch_size, n_token, vocab_size)
        next_logits = logits[
            :, -1, :
        ]  # (batch_size, vocab_size); extracting logits of next token
        if top_k > 0:
            top_logits, _ = torch.topk(next_logits, top_k)
            next_logits = torch.where(
                next_logits < top_logits[:, -1],
                torch.tensor([-torch.inf]).to(logits.device),
                next_logits,
            )  # (batch_size, vocab_size)
        if temperature > 0.0:
            # New (not in book): numerical stability tip to get equivalent results on mps device
            # subtract rowwise max before softmax
            scaled_logits = next_logits / temperature
            scaled_logits = (
                scaled_logits - scaled_logits.max(dim=-1, keepdim=True).values
            )
            probas = torch.softmax(scaled_logits, dim=-1)
            next_ids = torch.multinomial(probas, num_samples=1)  # (batch_size, 1)
        else:
            next_ids = torch.argmax(
                next_logits, dim=-1, keepdim=True
            )  # (batch_size, 1)
        if next_ids == eos_id:  # TODO this will raise an error if batch_size > 1
            break
        idx = torch.cat((idx, next_ids), dim=-1)  # (batch_size, n_token+1)
    return idx


def text_to_token_ids(text, tokenizer):
    enc = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    idx = torch.unsqueeze(torch.tensor(enc), dim=0)
    return idx


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(torch.squeeze(token_ids, dim=0).tolist())


def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss"):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()

    ax2 = ax1.twiny()
    ax2.plot(examples_seen, train_values, alpha=0)
    ax2.set_xlabel("Examples seen")
    fig.tight_layout()
    plt.savefig(f"{label}-plot.pdf")
    plt.show()
