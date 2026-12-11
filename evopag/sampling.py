"""Target-conditioned supervision for the same overwrite action used at inference."""
from __future__ import annotations
import math
import random
from collections import defaultdict
from .assembly import legal_starts


class TargetSampler:
    def __init__(self, targets, patterns, seed=2025, max_pattern_len=0):
        self.rng = random.Random(seed)
        self.pool = {p['sequence']: float(p['weight']) for p in patterns
                     if (max_pattern_len <= 0 or p['length'] <= max_pattern_len)}
        self.keys = list(self.pool)
        self.examples = []
        # Sequence-local occurrence maps; overlapping positions are retained.
        lengths = sorted({len(p) for p in self.keys})
        for target in targets:
            occurs = defaultdict(list)
            for k in lengths:
                if k > len(target):
                    break
                for j in range(len(target) - k + 1):
                    s = target[j:j+k]
                    if s in self.pool:
                        occurs[s].append(j)
            if occurs:
                self.examples.append((target, dict(occurs)))
        if not self.examples:
            raise ValueError('No target has a fragment in the training pool')

    def sample(self, negative_fraction=0.2):
        rng = self.rng
        target, occurs = rng.choice(self.examples)
        # Negative means no EXACT occurrence in this natural target; it is not an
        # experimentally measured inactivity label and does not prohibit novelty.
        negative = rng.random() < negative_fraction
        candidates = [p for p in self.keys if len(p) <= len(target) and p not in occurs] if negative else []
        if candidates:
            pattern = rng.choice(candidates)
            selected_start = None
            masked_ratio = rng.uniform(0.15, 0.60)
        else:
            negative = False
            pos_keys = list(occurs)
            # Square-root weighting avoids single-letter or highly repeated domination.
            weights = [math.sqrt(self.pool[p]) for p in pos_keys]
            pattern = rng.choices(pos_keys, weights=weights, k=1)[0]
            selected_start = rng.choice(occurs[pattern])
            masked_ratio = 1.0 if rng.random() < 0.15 else rng.uniform(0.15, 0.90)
        letters = list(target)
        count = max(1, min(len(target), round(len(target) * masked_ratio)))
        mask_indices = set(rng.sample(range(len(target)), count))
        if selected_start is not None:
            # Force at least one empty position in a true reconstruction window.
            mask_indices.add(rng.randrange(selected_start, selected_start + len(pattern)))
        if negative and len(mask_indices) == len(target):
            mask_indices.remove(rng.randrange(len(target)))
        for pos in mask_indices:
            letters[pos] = '-'
        # Occasionally introduce a wrong filled residue. Overwrite can correct it.
        if selected_start is not None and len(mask_indices) < len(target) and rng.random() < 0.20:
            spots = [j for j in range(selected_start, selected_start + len(pattern)) if j not in mask_indices]
            if spots:
                j = rng.choice(spots)
                letters[j] = rng.choice([aa for aa in 'ACDEFGHIKLMNPQRSTVWY' if aa != target[j]])
        canvas = ''.join(letters)
        legal = set(legal_starts(canvas, pattern))
        correct = [] if negative else [j for j in occurs[pattern] if j in legal]
        if not negative and not correct:
            raise AssertionError('Constructed a positive sample without a valid overwrite')
        return {'target': target, 'canvas': canvas, 'pattern': pattern,
                'positions': correct, 'negative': negative}


def soft_ce(logits, positions):
    """Soft labels: divide probability evenly among all correct starts, else SKIP."""
    import torch
    if positions:
        target = torch.zeros_like(logits)
        for j in positions:
            target[j] = 1.0 / len(positions)
    else:
        target = torch.zeros_like(logits)
        target[-1] = 1.0
    return -(target * torch.log_softmax(logits.float(), dim=-1)).sum()
