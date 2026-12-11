"""Contract test for public lppack 3.0 POM output (no network needed)."""
import sys
import types
from evopag.io import write_fasta, read_json
from evopag.pool import extract_pool


def test_extract_pool_from_pom_v3(tmp_path, monkeypatch):
    calls = []
    fake = types.SimpleNamespace(__version__='3.0.0')
    def get_lp(targets, **kwargs):
        calls.append(list(targets))
        assert kwargs['mode'] == 'cpu'
        return {'ladderpath-index': 5, 'order-index': 3}
    fake.get_ladderpath = get_lp
    fake.POM_from_JSON = lambda lpjson, display_str: (
        {0: {'A': 3, 'C': 2, 'D': 2}, 1: {'ACD': 2}}, '')
    monkeypatch.setitem(sys.modules, 'lppack', fake)
    source = tmp_path / 'parents.fasta'
    write_fasta(source, [('a', 'ACDACD'), ('b', 'ACDGH')])
    obj = extract_pool(source, tmp_path / 'results')
    assert calls == [['ACDACD', 'ACDGH']]
    assert obj['parent_count'] == 2
    assert obj['extraction'] == 'global'
    saved = read_json(tmp_path / 'results/pattern_pool.json')
    assert saved['schema'] == 'evopag-pattern-pool-v1'
    assert 'ACD' in [p['sequence'] for p in saved['patterns']]
