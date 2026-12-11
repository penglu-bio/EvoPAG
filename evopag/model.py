"""ESM2-conditioned fragment placement for EvoPAG."""
from __future__ import annotations
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .assembly import legal_starts


class PlacementHead(nn.Module):
    """Score each K-residue window using aligned pattern/window features and context.

    The last logit means SKIP (not STOP). Invalid overwrite windows are masked.
    The model explicitly compares Pattern residue i with Canvas window residue i.
    """
    def __init__(self, dim=1280, hidden=256):
        super().__init__()
        self.norm_c = nn.LayerNorm(dim)
        self.norm_p = nn.LayerNorm(dim)
        self.window_mlp = nn.Sequential(nn.Linear(dim * 5 + 4, hidden),
                                        nn.GELU(), nn.Linear(hidden, hidden // 2),
                                        nn.GELU(), nn.Linear(hidden // 2, 1))
        self.aligned_scale = nn.Parameter(torch.tensor(1.0))
        self.null_mlp = nn.Sequential(nn.Linear(dim * 2 + 2, hidden // 2),
                                      nn.GELU(), nn.Linear(hidden // 2, 1))

    def forward(self, canvas_feats, pattern_feats, canvas: str, pattern: str):
        L, K = len(canvas), len(pattern)
        if canvas_feats.shape[0] != L or pattern_feats.shape[0] != K:
            raise ValueError('ESM token features and amino-acid lengths disagree')
        c = self.norm_c(canvas_feats).float()
        p = self.norm_p(pattern_feats).float()
        pmean, cmean = p.mean(0), c.mean(0)
        if K > L:
            scores = c.new_empty((0,))
        else:
            # unfold(0,K,1): [number of starts, dim, K].
            windows = c.unfold(0, K, 1).permute(0, 2, 1)
            n = windows.shape[0]
            winmean = windows.mean(1)
            aligned = (windows * p.unsqueeze(0)).mean(dim=(1, 2))
            left = c[torch.arange(n, device=c.device).sub(1).clamp(min=0)]
            right = c[torch.arange(n, device=c.device).add(K).clamp(max=L-1)]
            starts = torch.arange(n, device=c.device, dtype=torch.float32)
            known = sum(x != '-' for x in canvas) / L
            pos = torch.stack((starts/L, (starts+K)/L,
                               torch.full_like(starts, known),
                               torch.full_like(starts, K/L)), dim=-1)
            feature = torch.cat((pmean.expand(n, -1), winmean,
                                 cmean.expand(n, -1), left, right, pos), dim=-1)
            scores = self.window_mlp(feature).squeeze(-1) + self.aligned_scale * aligned
            allowed = set(legal_starts(canvas, pattern))
            mask = torch.tensor([j in allowed for j in range(n)], dtype=torch.bool, device=c.device)
            scores = scores.masked_fill(~mask, -1e4)
        known = sum(x != '-' for x in canvas) / max(L, 1)
        null_features = torch.cat((pmean, cmean, c.new_tensor([known, K / max(L, 1)])))
        null_logit = self.null_mlp(null_features).view(1)
        # On a completely empty canvas, at least one fragment must be placed.
        if known == 0 and len(scores):
            null_logit = null_logit.new_full((1,), -1e4)
        return torch.cat((scores, null_logit), dim=0)


class EvoPAG(nn.Module):
    def __init__(self, esm_weights, hidden=256):
        super().__init__()
        import esm  # Import lazily so pure Python unit tests do not need fair-esm.
        # Most users can use ``--esm-weights auto``. fair-esm then downloads the
        # official ESM2-650M files to the normal PyTorch cache on first use.
        # Offline users can pass a local checkpoint path instead.
        if str(esm_weights).lower() == 'auto':
            print('Loading ESM2-650M with fair-esm (first run may download ~2.6 GB)...', flush=True)
            try:
                self.esm, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            except Exception as exc:
                raise RuntimeError(
                    'Could not download/load ESM2-650M automatically. '
                    'If this machine is offline, download the official ESM2 files '
                    'and pass --esm-weights /path/to/esm2_t33_650M_UR50D.pt.'
                ) from exc
            self.esm_filename = 'esm2_t33_650M_UR50D.pt'
        else:
            path = Path(esm_weights).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f'Missing local ESM weights: {path}')
            print(f'Loading local ESM2-650M model: {path}', flush=True)
            try:
                self.esm, self.alphabet = esm.pretrained.load_model_and_alphabet_local(str(path))
            except Exception as exc:
                raise RuntimeError(
                    'Could not load the local ESM2 checkpoint. Keep the official '
                    'esm2_t33_650M_UR50D-contact-regression.pt file in the same folder.'
                ) from exc
            self.esm_filename = path.name

        self.convert = self.alphabet.get_batch_converter()
        self.dim = self.esm.embed_tokens.embedding_dim
        self.head = PlacementHead(self.dim, hidden)
        self.set_stage('head')

    def set_stage(self, stage='head', unfreeze_top=6):
        if stage not in ('head', 'top'):
            raise ValueError('Stage must be head or top')
        for param in self.esm.parameters():
            param.requires_grad_(False)
        self.stage = stage
        self.unfreeze_top = int(unfreeze_top) if stage == 'top' else 0
        if stage == 'top':
            if not 1 <= unfreeze_top <= len(self.esm.layers):
                raise ValueError('Invalid number of ESM top layers')
            for layer in self.esm.layers[-unfreeze_top:]:
                for param in layer.parameters():
                    param.requires_grad_(True)
        # Keep ESM dropout off for deterministic embeddings, including fine-tuning.
        self.esm.eval()

    def forward_pairs(self, canvases, patterns):
        if len(canvases) != len(patterns) or not canvases:
            raise ValueError('Expect nonempty paired Canvas/Pattern lists')
        entries = [(f'canvas_{i}', s.replace('-', '<mask>')) for i, s in enumerate(canvases)]
        entries += [(f'pattern_{i}', p) for i, p in enumerate(patterns)]
        _, _, tokens = self.convert(entries)
        tokens = tokens.to(next(self.parameters()).device)
        # Encoder is frozen during head training; do not store its backward graph.
        with torch.set_grad_enabled(self.stage == 'top' and torch.is_grad_enabled()):
            reps = self.esm(tokens, repr_layers=[len(self.esm.layers)], return_contacts=False)
            reps = reps['representations'][len(self.esm.layers)]
        batch_size = len(canvases)
        result = []
        for i, (canvas, pattern) in enumerate(zip(canvases, patterns)):
            cfeat = reps[i, 1:len(canvas) + 1, :]
            pfeat = reps[i + batch_size, 1:len(pattern) + 1, :]
            result.append(self.head(cfeat, pfeat, canvas, pattern))
        return result

    def portable_state(self, hidden=256):
        """Save head + tuned top layers only; reconstruct frozen ESM from local base file."""
        tuned = {k: v.detach().cpu() for k, v in self.esm.state_dict().items()
                 if self.stage == 'top' and k.startswith(tuple(f'layers.{i}.' for i in
                     range(len(self.esm.layers) - self.unfreeze_top, len(self.esm.layers))))}
        return {'format': 'evopag-v0.1', 'esm_filename': self.esm_filename,
                'dim': self.dim, 'hidden': hidden, 'stage': self.stage,
                'unfreeze_top': self.unfreeze_top,
                'head_state': {k:v.detach().cpu() for k,v in self.head.state_dict().items()},
                'esm_tuned_state': tuned}

    def load_portable(self, path):
        try:
            state = torch.load(path, map_location='cpu', weights_only=False)
        except TypeError:  # Older supported torch versions.
            state = torch.load(path, map_location='cpu')
        if state['format'] != 'evopag-v0.1' or state['dim'] != self.dim:
            raise ValueError('EvoPAG checkpoint is incompatible with encoder')
        if state['esm_filename'] != self.esm_filename:
            raise ValueError('Checkpoint was trained using a different ESM filename')
        self.head.load_state_dict(state['head_state'], strict=True)
        if state['esm_tuned_state']:
            self.esm.load_state_dict(state['esm_tuned_state'], strict=False)
        return state
