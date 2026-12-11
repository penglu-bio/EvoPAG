"""Optional real ESM2-650M CUDA forward/backward test."""
import os
from pathlib import Path
import pytest


@pytest.mark.gpu
def test_esm2_650m_load_and_head_backward():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")

    raw = os.environ.get("ESM_WEIGHTS")
    if not raw:
        pytest.skip("Set ESM_WEIGHTS to a local esm2_t33_650M_UR50D.pt file")

    weights = Path(raw)
    if not weights.is_file():
        pytest.skip(f"ESM_WEIGHTS does not exist: {weights}")

    from evopag.model import EvoPAG
    from evopag.sampling import soft_ce

    model = EvoPAG(weights).to("cuda")
    assert model.dim == 1280
    logits = model.forward_pairs(["--ACD--", "-----"], ["ACD", "A"])
    assert len(logits) == 2 and logits[0].shape == (6,)
    loss = soft_ce(logits[0], [0]) + soft_ce(logits[1], [0])
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in model.head.parameters())
