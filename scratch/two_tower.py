"""A tiny two-tower embedding model trained from scratch (phase 6): BPE tokens -> token
embeddings -> mean pooling -> one projection per tower -> unit vectors; relevance is the dot
product (cosine) of the query vector and the product vector. Trained with InfoNCE on
train-split ESCI pairs (jobs/train_two_tower.py, docs/fundamentals/embeddings.md).

Needs the local-only `embed` dependency group (torch).

What is deliberately missing compared with MiniLM: no attention (word order is invisible
after mean pooling), no pretraining (everything is learned from ~46K pairs), and a vocabulary
learned from product titles only.
"""

import torch
from torch import nn

from scratch.bpe import BPE, UNK

PAD_ID, UNK_ID = 0, 1


class Vocab:
    """BPE tokens -> integer ids (0 = padding, 1 = unknown)."""

    def __init__(self, bpe: BPE) -> None:
        self.bpe = bpe
        tokens = [t for t in bpe.vocab if t != UNK]
        self.ids = {t: i + 2 for i, t in enumerate(tokens)}
        self.tokens = ["<pad>", UNK, *tokens]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.ids.get(t, UNK_ID) for t in self.bpe.encode(text)][:max_len]
        return ids or [UNK_ID]

    def batch(self, texts: list[str], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encode(t, max_len) for t in texts]
        width = max(len(e) for e in encoded)
        ids = torch.full((len(texts), width), PAD_ID, dtype=torch.long)
        for i, e in enumerate(encoded):
            ids[i, : len(e)] = torch.tensor(e)
        return ids, ids != PAD_ID


class TwoTower(nn.Module):
    def __init__(self, vocab_size: int, dim: int) -> None:
        super().__init__()
        # One token table for both towers: queries are short and few, so sharing lets
        # product titles teach query tokens too. Each tower has its own projection.
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=PAD_ID)
        self.query_proj = nn.Linear(dim, dim)
        self.doc_proj = nn.Linear(dim, dim)
        nn.init.normal_(self.embed.weight, std=0.1)
        with torch.no_grad():
            self.embed.weight[PAD_ID].zero_()

    def _pool(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean of the token vectors, ignoring padding."""
        vecs = self.embed(ids) * mask.unsqueeze(-1)
        return vecs.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)

    def encode_query(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.query_proj(self._pool(ids, mask)), dim=-1)

    def encode_doc(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.doc_proj(self._pool(ids, mask)), dim=-1)


def in_batch_info_nce(
    q: torch.Tensor, d: torch.Tensor, query_keys: list[int], scale: float
) -> torch.Tensor:
    """InfoNCE with in-batch negatives: query i should score its own product d_i higher than
    every other product in the batch (a softmax over the batch, cross-entropy on the
    diagonal). Other products of the *same* query in the batch are also relevant, so they are
    masked out instead of being pushed away (false negatives)."""
    logits = scale * q @ d.T  # (B, B) cosine similarities, sharpened by the scale
    keys = torch.tensor(query_keys)
    same_query = keys[:, None] == keys[None, :]
    same_query.fill_diagonal_(False)
    logits = logits.masked_fill(same_query, float("-inf"))
    return nn.functional.cross_entropy(logits, torch.arange(q.shape[0]))


def nearest_tokens(model: TwoTower, vocab: Vocab, token: str, k: int) -> list[str]:
    """Tokens whose learned embeddings are closest (cosine) to `token`'s."""
    if token not in vocab.ids:
        return []
    table = nn.functional.normalize(model.embed.weight.detach(), dim=-1)
    sims = table @ table[vocab.ids[token]]
    sims[[PAD_ID, UNK_ID, vocab.ids[token]]] = -2
    return [vocab.tokens[i] for i in sims.topk(k).indices.tolist()]
