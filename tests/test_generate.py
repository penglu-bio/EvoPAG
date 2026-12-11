import random
import torch
from evopag.generate import generate_one

class PredictableModel:
    def forward_pairs(self, canvases, patterns):
        canvas, p = canvases[0], patterns[0]
        n = len(canvas) - len(p) + 1
        from evopag.assembly import legal_starts
        allowed = set(legal_starts(canvas, p))
        # Make left-most LEGAL overwrite almost certain. SKIP is heavily discouraged.
        return [torch.tensor([5.0 - 100 * j if j in allowed else -1e4
                              for j in range(n)] + [-1e4])]


def test_two_phase_genpep_assembly_outputs_contiguous_peptide():
    torch.manual_seed(1)
    seq, hist, status = generate_one(PredictableModel(), ['A'], [1.0],
                                     random.Random(1), min_len=3, max_len=5,
                                     max_steps=25, patience=10, gap_attempts=25)
    assert status == 'success'
    assert 3 <= len(seq) <= 5 and set(seq) == {'A'}
    assert any(item['phase'] == 'choose_candidate' for item in hist)
