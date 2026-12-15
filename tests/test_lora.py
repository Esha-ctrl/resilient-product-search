"""Own LoRA, layer freezing and InfoNCE. Skipped where torch is not installed (CI)."""

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from search.train.bi_encoder import (  # noqa: E402
    LoRALinear,
    TrainConfig,
    apply_lora,
    info_nce,
    lr_lambda,
    merge_lora,
    peak_rss_mb,
)


def test_lora_starts_as_identity_and_merges_exactly():
    torch.manual_seed(0)
    base = nn.Linear(8, 4)
    lora = LoRALinear(base, rank=2, alpha=4)
    lora.eval()
    x = torch.randn(3, 8)
    assert torch.allclose(lora(x), base(x))  # B is zero at init
    with torch.no_grad():
        lora.lora_b.weight.normal_()
    merged = lora.merged()
    assert torch.allclose(merged(x), lora(x), atol=1e-6)
    assert not any(p.requires_grad for p in lora.base.parameters())


def test_apply_lora_trains_only_adapters():
    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.query, self.key, self.value, self.dense = (nn.Linear(4, 4) for _ in range(4))

    model = nn.Sequential(Attn(), Attn())
    n = apply_lora(model, TrainConfig(lora_rank=2))
    assert n == 6
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    merge_lora(model)
    assert not any(isinstance(mod, LoRALinear) for mod in model.modules())


def test_info_nce_prefers_matching_pairs_and_respects_weights():
    q = nn.functional.normalize(torch.eye(3), dim=-1)
    good = info_nce(q, q.clone(), -q.clone(), torch.ones(3), 20.0)
    bad = info_nce(q, q.roll(1, 0), q.clone(), torch.ones(3), 20.0)
    assert good < bad
    w = torch.tensor([1.0, 0.0, 0.0])
    assert torch.isfinite(info_nce(q, q.clone(), -q.clone(), w, 20.0))


def test_lr_schedule_warms_up_then_decays():
    vals = [lr_lambda(s, total=100, warmup=10) for s in range(100)]
    assert vals[0] < vals[9] <= 1.0
    assert vals[10] == pytest.approx(1.0)
    assert vals[-1] < 0.01


def test_peak_rss_is_measured():
    # Regression (runbook 15): the Windows call returned None without explicit ctypes types.
    mb = peak_rss_mb()
    assert mb is not None and mb > 10
