"""Regression tests for the exact user-defined genPep overwrite semantics."""
from evopag.assembly import legal_starts, overwrite, span_length, trim_outer_gaps


def test_cover_with_one_gap_can_replace_filled_residues():
    new, ok = overwrite('--AB-', 'ACD', 1)
    assert ok and new == '-ACD-'
    new2, ok2 = overwrite(new, 'CD', 1)
    assert not ok2 and new2 == '-ACD-'


def test_full_window_is_illegal_even_if_identical():
    assert 1 not in legal_starts('-ACD-', 'AC')
    assert overwrite('-ACD-', 'AC', 1) == ('-ACD-', False)
    assert overwrite('---', 'ACD', 1) == ('---', False)  # out of bounds


def test_span_and_outer_trimming_do_not_delete_internal_gaps():
    seq = '---ACD--KLRGH----'
    assert span_length(seq) == len('ACD--KLRGH')
    assert trim_outer_gaps(seq) == 'ACD--KLRGH'
