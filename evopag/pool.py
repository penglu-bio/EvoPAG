"""Adapt the public lppack POM format to the weighted genPep fragment pool."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from .io import is_standard, read_csv, read_fasta, read_json, write_json


def load_parent_sequences(path):
    path = Path(path)
    if path.suffix.lower() in {'.fasta', '.faa', '.fa'}:
        seqs = [s for _, s in read_fasta(path)]
        scores = [100.0] * len(seqs)   # Equal scores: only multiplicity * length changes sampling.
    else:
        rows = read_csv(path)
        if not rows or 'Peptides' not in rows[0]:
            raise ValueError('Expected FASTA or CSV with a Peptides column')
        seqs = [r['Peptides'].strip() for r in rows]
        # Score is optional. Equal score 100 means sampling is controlled by
        # Pattern multiplicity and length, matching the validated EvoPAG run.
        if 'Score' in rows[0]:
            scores = [float(r['Score']) for r in rows]
        else:
            scores = [100.0] * len(seqs)
    if any(not is_standard(s) or len(s) < 2 for s in seqs):
        raise ValueError('Ladderpath parents must have >=2 standard uppercase amino acids')
    if len(set(seqs)) != len(seqs):
        raise ValueError('Please deduplicate exact parent sequences before Ladderpath extraction')
    if any(v < 0 for v in scores):
        raise ValueError('Parent sampling scores must be nonnegative')
    return seqs, scores


def pattern_weight(pattern, multiplicity, parents, scores):
    """Same genPep weight: parent occurrence-weighted mean * POM multiplicity * length.

    str.count() is intentionally non-overlapping, matching genPep.py's scoring rule.
    Position supervision elsewhere uses overlapping starts, matching find_all().
    """
    counts = [s.count(pattern) for s in parents]
    n = sum(counts)
    mean = sum(c * score for c, score in zip(counts, scores)) / n if n else 0.0
    return mean, mean * multiplicity * len(pattern)


def pom_to_patterns(pom, parents, scores, min_len=1, max_len=0):
    """POM format in lppack v3: {level: {sequence: multiplicity}}."""
    combined = defaultdict(int)
    for level, entries in pom.items():
        if not isinstance(entries, dict):
            raise TypeError('Unsupported POM format: expected level -> {pattern: multiplicity}')
        for seq, mult in entries.items():
            if is_standard(seq) and len(seq) >= min_len and (max_len == 0 or len(seq) <= max_len):
                combined[seq] += int(mult)
    patterns = []
    for seq, mult in sorted(combined.items()):
        if mult <= 0:
            continue
        parent_score, weight = pattern_weight(seq, mult, parents, scores)
        if weight > 0:
            patterns.append({'sequence': seq, 'length': len(seq), 'multiplicity': mult,
                             'parent_score': parent_score, 'weight': weight})
    if not patterns:
        raise ValueError('No positive-weight patterns extracted')
    return patterns


def extract_pool(input_path, out_dir, min_len=1, max_len=0, batch_size=0):
    """Extract using lppack 3.0.0; batch_size=0 means one exact global POM.

    The opt-in batch mode trades global-hierarchy fidelity for lower peak runtime.
    """
    try:
        import lppack as lp
    except ImportError as exc:
        raise RuntimeError('Install EvoPAG with `pip install -e .`; this installs the pinned lppack 3.0.0 dependency') from exc
    if getattr(lp, '__version__', None) != '3.0.0':
        raise RuntimeError(f"Expected lppack 3.0.0, got {getattr(lp, '__version__', 'unknown')}")
    parents, scores = load_parent_sequences(input_path)
    batch_size = batch_size or len(parents)
    combined_pom = defaultdict(lambda: defaultdict(int))
    lpjsons = []
    for batch_index, first in enumerate(range(0, len(parents), batch_size)):
        subset = parents[first:first + batch_size]
        print(f'Ladderpath batch {batch_index + 1}: {len(subset)} parents', flush=True)
        lpjson = lp.get_ladderpath(subset, fill_ladderons_STR=True,
                                   save_file_name=None, show_version=False, mode='cpu')
        pom, _ = lp.POM_from_JSON(lpjson, display_str=False)
        for level, entries in pom.items():
            for pattern, mult in entries.items():
                combined_pom[int(level)][pattern] += int(mult)
        # Raw LPJSON may be large. Save a per-batch file only when requested separately.
        lpjsons.append({'batch': batch_index, 'n_parents': len(subset),
                        'ladderpath_index': lpjson['ladderpath-index'],
                        'order_index': lpjson['order-index']})
    patterns = pom_to_patterns(combined_pom, parents, scores, min_len=min_len, max_len=max_len)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {'schema': 'evopag-pattern-pool-v1', 'source': str(input_path),
            'lppack_version': lp.__version__, 'parent_count': len(parents),
            'min_parent_length': min(map(len, parents)), 'max_parent_length': max(map(len, parents)),
            'extraction': 'global' if batch_size == len(parents) else f'batched_{batch_size}',
            'weight_formula': 'occurrence-weighted parent score * POM multiplicity * pattern length',
            'patterns': patterns}
    write_json(out / 'pattern_pool.json', meta)
    write_json(out / 'extraction_audit.json', lpjsons)
    print(f'Pattern pool: {len(patterns)} patterns -> {out / "pattern_pool.json"}')
    return meta


def load_pool(path):
    obj = read_json(path)
    if obj.get('schema') != 'evopag-pattern-pool-v1':
        raise ValueError('Unrecognized pattern pool schema')
    if not obj['patterns'] or sum(p['weight'] for p in obj['patterns']) <= 0:
        raise ValueError('Empty or zero-weight pattern pool')
    return obj
