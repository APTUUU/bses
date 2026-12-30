"""S1 sample stories (docs/protocols/gpt_case_study.md, section 4): autoregressive sampling, written for this study (nanoGPT's `generate` was
not copied).

The prompt's tokens (frozen tokenizer, special-token text as plain text, no end-of-text token in front), then n_new tokens,
each drawn from the full softmax of the last position's logits divided by the temperature (no top-k), with the context
cropped to the last block_size tokens. One torch.Generator on the model's device, seeded with `seed`, per prompt. The
model runs in evaluation mode (no dropout), with the same autocast as the training.
"""
from __future__ import annotations

PROMPTS = ("Once upon a time,", "One day, a little girl named Lily", "The dog was very sad because")
SEED = 2026
TEMPERATURE = 0.8
N_NEW = 200


def sample_ids(model, prompt_ids: list[int], *, n_new: int = N_NEW, temperature: float = TEMPERATURE, seed: int = SEED,
               amp: str = "bf16") -> list[int]:
    """The prompt's ids followed by n_new sampled ids."""
    import torch

    from case_study.train import _autocast

    dev = next(model.parameters()).device
    dev_name = str(dev)
    x = torch.tensor([list(prompt_ids)], dtype=torch.long, device=dev)
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed))
    block = model.config.block_size
    model.eval()
    with torch.no_grad(), _autocast(dev_name, amp):
        for _ in range(n_new):
            logits, _ = model(x[:, -block:])
            probs = torch.softmax(logits[:, -1, :].float() / temperature, dim=-1)
            x = torch.cat([x, torch.multinomial(probs, 1, generator=g)], dim=1)
    return x[0].tolist()


def sample_text(model, tok, prompt: str, **kw) -> str:
    """The prompt and its continuation, decoded with the tokenizer (end-of-text tokens shown as they are)."""
    from case_study.data import decode, encode_story

    return decode(tok, sample_ids(model, encode_story(tok, prompt), **kw))
