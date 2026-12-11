from evopag.pool import pattern_weight, pom_to_patterns


def test_weight_includes_parent_occurrences_pom_multiplicity_length():
    mean, weight = pattern_weight('ACD', 4, ['ACDGH', 'ACDACD'], [80, 100])
    assert mean == (80 + 2 * 100) / 3
    assert weight == mean * 4 * 3


def test_pom_v3_format_and_single_residues():
    pom = {0: {'A': 3, 'C': 2}, 1: {'AC': 2}}
    patterns = pom_to_patterns(pom, ['ACAC', 'ACD'], [100, 100])
    assert {p['sequence'] for p in patterns} == {'A', 'C', 'AC'}
    assert next(p for p in patterns if p['sequence'] == 'AC')['weight'] == 400
