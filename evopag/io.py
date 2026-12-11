"""Small FASTA/CSV and reproducibility utilities (no heavyweight dependencies)."""
from __future__ import annotations
import csv
import hashlib
import json
import random
from pathlib import Path

AMINO_ACIDS = frozenset('ACDEFGHIKLMNPQRSTVWY')


def is_standard(seq: str) -> bool:
    return bool(seq) and all(c in AMINO_ACIDS for c in seq)


def read_fasta(path):
    """Return ordered (header, sequence) pairs, supporting wrapped FASTA lines."""
    records, name, parts = [], None, []
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            if name is not None:
                records.append((name, ''.join(parts)))
            name, parts = line[1:], []
        elif name is None:
            raise ValueError(f'Sequence before FASTA header in {path}')
        else:
            parts.append(line)
    if name is not None:
        records.append((name, ''.join(parts)))
    if not records:
        raise ValueError(f'No FASTA sequences: {path}')
    return records


def write_fasta(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'>{name}\n{seq}\n' for name, seq in records), encoding='utf-8')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
