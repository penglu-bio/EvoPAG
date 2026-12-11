"""Run after setup installs the pinned, PUBLIC lppack release."""
import pytest

def test_lppack_v3_small_real_pool(tmp_path):
    lp = pytest.importorskip('lppack')
    if getattr(lp, '__version__', '') != '3.0.0':
        pytest.skip('requires pinned lppack v3.0.0')
    from evopag.io import write_fasta
    from evopag.pool import extract_pool
    fasta = tmp_path / 'small.fasta'
    write_fasta(fasta, [('a', 'ACDACDGH'), ('b', 'ACDGHGH')])
    obj = extract_pool(fasta, tmp_path / 'pool')
    assert obj['patterns']
    assert any(p['sequence'] == 'A' for p in obj['patterns'])
