"""Exercise actual training/checkpoint code with a tiny TEST encoder (not real ESM)."""
import sys
import types
from argparse import Namespace
import torch
from torch import nn
from evopag.io import write_fasta, write_json
from evopag.train import train
from evopag.model import EvoPAG


class FakeAlphabet:
    def get_batch_converter(self):
        def batch_converter(entries):
            import re
            split = [re.findall(r'<mask>|[A-Z]', seq) for _, seq in entries]
            toks = torch.zeros(len(entries), max(map(len, split)) + 2, dtype=torch.long)
            for i, items in enumerate(split):
                toks[i, 0] = 1
                toks[i, len(items) + 1] = 2
                for j, tok in enumerate(items, 1):
                    toks[i, j] = 3 if tok == '<mask>' else 4 + (ord(tok) - 65)
            return [x[0] for x in entries], [x[1] for x in entries], toks
        return batch_converter


class FakeESM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])

    def forward(self, toks, repr_layers, return_contacts):
        rep = self.embed_tokens(toks)
        for layer in self.layers:
            rep = torch.tanh(layer(rep))
        return {'representations': {2: rep}}


def test_training_and_portable_checkpoint(tmp_path, monkeypatch):
    fake = types.SimpleNamespace(pretrained=types.SimpleNamespace(
        load_model_and_alphabet_local=lambda _: (FakeESM(), FakeAlphabet())))
    monkeypatch.setitem(sys.modules, 'esm', fake)
    weights = tmp_path / 'esm2_t33_650M_UR50D.pt'
    weights.touch()
    train_fasta, val_fasta = tmp_path / 'train.fasta', tmp_path / 'val.fasta'
    write_fasta(train_fasta, [('a','ACDACD'), ('b','ACDGH'), ('c','GHACD')])
    write_fasta(val_fasta, [('d','ACDGG')])
    patterns = [{'sequence': p, 'length': len(p), 'weight': 1.0} for p in
                ('A','C','D','G','H','ACD','CD','GH')]
    pool = tmp_path / 'pool.json'
    write_json(pool, {'schema':'evopag-pattern-pool-v1', 'patterns':patterns})
    args = Namespace(train_fasta=str(train_fasta), val_fasta=str(val_fasta),
        pool=str(pool), esm_weights=str(weights), out=str(tmp_path / 'out'),
        init=None, stage='head', unfreeze_top=1, epochs=1, batch_size=2,
        accum_steps=2, lr=0.001, weight_decay=0.01, hidden=32,
        train_examples=6, val_examples=2, negative_fraction=0.2,
        max_pattern_len=0, patience=2, seed=2025, amp=False, allow_cpu=True)
    train(args)
    ckpt = tmp_path / 'out' / 'best.pt'
    assert ckpt.is_file()
    model = EvoPAG(weights, hidden=32)
    state = model.load_portable(ckpt)
    assert state['stage'] == 'head' and state['esm_tuned_state'] == {}
    # A top-layer checkpoint contains only trainable ESM layers, not all 650M weights.
    model.set_stage('top', unfreeze_top=1)
    tuned = model.portable_state(hidden=32)
    assert tuned['esm_tuned_state']
    assert all(k.startswith('layers.1.') for k in tuned['esm_tuned_state'])


def test_auto_esm_loader_uses_official_650m_entrypoint(tmp_path, monkeypatch):
    calls = []
    fake = types.SimpleNamespace(pretrained=types.SimpleNamespace(
        esm2_t33_650M_UR50D=lambda: (calls.append("auto") or FakeESM(), FakeAlphabet()),
        load_model_and_alphabet_local=lambda _: (FakeESM(), FakeAlphabet()),
    ))
    monkeypatch.setitem(sys.modules, 'esm', fake)
    model = EvoPAG('auto', hidden=32)
    assert calls == ['auto']
    assert model.esm_filename == 'esm2_t33_650M_UR50D.pt'
