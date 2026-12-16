"""From-scratch two-tower model (phase 6): pooling ignores padding, vectors are unit length,
order is invisible, the loss masks false negatives, and training separates a toy task.
Skipped where torch is not installed (CI)."""

import pytest

torch = pytest.importorskip("torch")

from scratch.bpe import BPE  # noqa: E402
from scratch.two_tower import (  # noqa: E402
    PAD_ID,
    TwoTower,
    Vocab,
    in_batch_info_nce,
    nearest_tokens,
)

TITLES = ["red kettle", "blue kettle", "dog bed", "cat bed", "phone charger", "usb charger"] * 5


def make(dim: int = 8) -> tuple[TwoTower, Vocab]:
    torch.manual_seed(0)
    vocab = Vocab(BPE.train(TITLES, 200))
    return TwoTower(len(vocab), dim), vocab


def test_padding_does_not_change_the_vector_and_vectors_are_unit_length():
    model, vocab = make()
    ids, mask = vocab.batch(["red kettle"], 4)
    padded = torch.cat([ids, torch.full((1, 3), PAD_ID)], dim=1)
    a = model.encode_doc(ids, mask)
    b = model.encode_doc(padded, padded != PAD_ID)
    assert torch.allclose(a, b)
    assert torch.allclose(a.norm(dim=-1), torch.ones(1))


def test_mean_pooling_cannot_see_word_order():
    model, vocab = make()
    v = model.encode_query(*vocab.batch(["dog bed", "bed dog"], 8))
    assert torch.allclose(v[0], v[1])


def test_info_nce_masks_other_positives_of_the_same_query():
    q = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    d = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    # rows 0 and 1 belong to the same query: each must not be pushed away from the other
    masked = in_batch_info_nce(q, d, [7, 7, 9], scale=10.0)
    logits = 10.0 * q @ d.T
    expected = torch.stack([
        -torch.log_softmax(logits[0, [0, 2]], 0)[0],
        -torch.log_softmax(logits[1, [1, 2]], 0)[0],
        -torch.log_softmax(logits[2], 0)[2],
    ]).mean()  # fmt: skip
    assert torch.allclose(masked, expected)


def test_training_learns_a_toy_matching_task():
    model, vocab = make(dim=16)
    pairs = [("kettle", "red kettle"), ("bed", "dog bed"), ("charger", "usb charger")]
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    for _ in range(100):
        q = model.encode_query(*vocab.batch([p[0] for p in pairs], 4))
        d = model.encode_doc(*vocab.batch([p[1] for p in pairs], 4))
        loss = in_batch_info_nce(q, d, [0, 1, 2], scale=10.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        q = model.encode_query(*vocab.batch([p[0] for p in pairs], 4))
        d = model.encode_doc(*vocab.batch([p[1] for p in pairs], 4))
    assert (q @ d.T).argmax(dim=1).tolist() == [0, 1, 2]
    assert nearest_tokens(model, vocab, "kettle</w>", 3)  # returns neighbours
    assert nearest_tokens(model, vocab, "absent</w>", 3) == []
