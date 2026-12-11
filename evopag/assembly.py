"""Exact overwrite-assembly semantics inherited from genPep (new implementation)."""
from __future__ import annotations
from dataclasses import dataclass

GAP = '-'


def legal_starts(canvas: str, pattern: str):
    """A window is legal iff it fits and contains at least one empty position."""
    k = len(pattern)
    if not k or k > len(canvas) or GAP in pattern:
        return []
    return [j for j in range(len(canvas) - k + 1) if GAP in canvas[j:j + k]]


def overwrite(canvas: str, pattern: str, start: int):
    """Replace the ENTIRE window; previous residues may be overwritten."""
    if start not in legal_starts(canvas, pattern):
        return canvas, False
    return canvas[:start] + pattern + canvas[start + len(pattern):], True


def span_length(canvas: str):
    positions = [i for i, c in enumerate(canvas) if c != GAP]
    return 0 if not positions else positions[-1] - positions[0] + 1


def trim_outer_gaps(canvas: str):
    return canvas.strip(GAP)
