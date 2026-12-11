import torch
from evopag.sampling import TargetSampler, soft_ce
from evopag.assembly import legal_starts


def test_positive_positions_are_valid_and_reference_true():
    patterns = [{'sequence': p, 'length': len(p), 'weight': 1.0} for p in ('A','C','D','AC','CD','ACD')]
    s = TargetSampler(['ACDACD'], patterns)
    for _ in range(50):
        ex = s.sample(negative_fraction=0)
        assert ex['positions']
        assert all(ex['target'][j:j+len(ex['pattern'])] == ex['pattern'] for j in ex['positions'])
        assert set(ex['positions']) <= set(legal_starts(ex['canvas'], ex['pattern']))


def test_soft_ce_backprop():
    logits = torch.tensor([0.0, 1.2, -2.0], requires_grad=True)
    loss = soft_ce(logits, [0, 1])
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert soft_ce(logits.detach(), []).item() > 0
