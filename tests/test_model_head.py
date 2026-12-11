import torch
from evopag.model import PlacementHead
from evopag.sampling import soft_ce


def test_placement_head_shapes_legal_window_mask_and_gradients():
    head = PlacementHead(dim=8, hidden=32)
    c, p = torch.randn(5, 8), torch.randn(3, 8)
    logits = head(c, p, '-ACD-', 'ACD')
    assert logits.shape == (4,)  # 5 - 3 + 1 starts plus SKIP.
    assert logits[1].item() < -1000  # 'ACD' has no dash.
    loss = soft_ce(logits, [0,2])
    loss.backward()
    assert head.window_mlp[0].weight.grad is not None


def test_all_blank_rejects_skip_at_first_step():
    h = PlacementHead(dim=8, hidden=32)
    logits = h(torch.randn(5,8), torch.randn(2,8), '-----', 'AC')
    assert logits[-1].item() < -1000
