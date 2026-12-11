"""Two-phase genPep-style assembly, with learned placement instead of natural addresses."""
from __future__ import annotations
import csv
import random
from pathlib import Path
import torch
from .assembly import legal_starts, overwrite, span_length, trim_outer_gaps
from .io import read_fasta, seed_all, write_fasta, write_json, is_standard
from .model import EvoPAG
from .pool import load_pool


def choose_fragment(rng, patterns, weights, max_length, single_aa_probability=0.0):
    """Pattern choice uses parent score * POM multiplicity * length, as in genPep."""
    allowed = [(p, w) for p, w in zip(patterns, weights) if len(p) <= max_length]
    if not allowed:
        raise ValueError('No fragment can fit in the current canvas')
    if single_aa_probability and rng.random() < single_aa_probability:
        singles = [(p, w) for p, w in allowed if len(p) == 1]
        if singles:
            allowed = singles
    return rng.choices([p for p, _ in allowed], weights=[w for _, w in allowed], k=1)[0]


def predict_start(model, canvas, pattern, temperature=1.0):
    logits = model.forward_pairs([canvas], [pattern])[0]
    legal = legal_starts(canvas, pattern)
    if not legal:
        return -1, []
    # Legal windows have already been masked in PlacementHead.
    probs = torch.softmax(logits.float() / max(temperature, 1e-5), dim=-1)
    idx = int(torch.multinomial(probs, 1).item())
    if idx == len(canvas) - len(pattern) + 1:
        return -1, logits.detach().cpu().tolist()
    if idx not in legal:
        raise AssertionError('The placement head selected an illegal overwrite window')
    return idx, logits.detach().cpu().tolist()


@torch.no_grad()
def generate_one(model, patterns, weights, rng, min_len, max_len, extended=2,
                 max_steps=2000, patience=160, gap_attempts=2000,
                 temp_start=1.5, temp_end=0.5):
    """Return (peptide or None, history, status); never hide incomplete sequences."""
    canvas = '-' * (max_len + extended)
    candidates = []
    history = []
    unchanged = 0
    for step in range(1, max_steps + 1):
        p = choose_fragment(rng, patterns, weights, len(canvas))
        fraction = (len(canvas) - canvas.count('-')) / len(canvas)
        temp = temp_start + (temp_end - temp_start) * fraction
        j, _ = predict_start(model, canvas, p, temp)
        new_canvas, ok = overwrite(canvas, p, j)
        history.append({'phase': 'assemble', 'step': step, 'pattern': p, 'position': j,
                        'accepted': ok, 'canvas': new_canvas, 'temperature': round(temp, 4)})
        if ok:
            canvas, unchanged = new_canvas, 0
            length = span_length(canvas)
            if min_len <= length <= max_len:
                # Bounded memory: preserve representative eligible historical states.
                candidates.append(canvas)
                if len(candidates) > 512:
                    candidates.pop(0)
            if length >= max_len:
                break
        else:
            unchanged += 1
            if unchanged >= patience:
                break
    if not candidates:
        return None, history, 'no_candidate_in_length_range'
    # genPep rule: randomly select a potential state, then trim OUTER gaps.
    canvas = trim_outer_gaps(rng.choice(candidates))
    history.append({'phase': 'choose_candidate', 'canvas': canvas})
    if not min_len <= len(canvas) <= max_len:
        raise AssertionError('Chosen potential sequence violates length bounds')
    unchanged = 0
    for step in range(1, gap_attempts + 1):
        if '-' not in canvas:
            break
        # Occasional one-residue fragments help finish isolated internal gaps.
        p = choose_fragment(rng, patterns, weights, len(canvas), single_aa_probability=0.25)
        fraction = (len(canvas) - canvas.count('-')) / len(canvas)
        temp = temp_start + (temp_end - temp_start) * fraction
        j, _ = predict_start(model, canvas, p, temp)
        new_canvas, ok = overwrite(canvas, p, j)
        history.append({'phase': 'fill_gaps', 'step': step, 'pattern': p,
                        'position': j, 'accepted': ok, 'canvas': new_canvas,
                        'temperature': round(temp, 4)})
        if ok:
            canvas, unchanged = new_canvas, 0
        else:
            unchanged += 1
            if unchanged >= patience:
                break
    if '-' in canvas:
        return None, history, 'unfilled_internal_gaps'
    if not is_standard(canvas):
        return None, history, 'nonstandard_residues'
    return canvas, history, 'success'


def generate(args):
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('No CUDA GPU detected. Re-run with --allow-cpu for a much slower CPU generation run.')
    seed_all(args.seed)
    rng = random.Random(args.seed)
    pool = load_pool(args.pool)
    patterns = [p['sequence'] for p in pool['patterns']]
    weights = [float(p['weight']) for p in pool['patterns']]
    min_len = args.min_len or int(pool['min_parent_length'])
    max_len = args.max_len or int(pool['max_parent_length'])
    if min_len < 1 or max_len < min_len:
        raise ValueError('Invalid generation length bounds')
    avoid = set()
    for p in args.avoid_fasta:
        avoid.update(s for _, s in read_fasta(p))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EvoPAG(args.esm_weights, hidden=args.hidden)
    state = model.load_portable(args.ckpt)
    if state['hidden'] != args.hidden:
        raise ValueError(f"Checkpoint expects --hidden {state['hidden']}")
    model.to(device).eval()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    results, histories, report = [], {}, []
    max_attempts = args.num_samples * args.max_retries
    for trial in range(1, max_attempts + 1):
        if len(results) == args.num_samples:
            break
        seq, hist, status = generate_one(model, patterns, weights, rng, min_len, max_len,
                                          args.extended, args.max_steps, args.patience,
                                          args.gap_attempts, args.temp_start, args.temp_end)
        if seq and (seq in avoid or any(s == seq for _, s in results)):
            status = 'duplicate_of_parent_or_previous_output'
            seq = None
        report.append({'trial': trial, 'status': status, 'output_length': len(seq) if seq else 0,
                       'steps': len(hist)})
        histories[f'trial_{trial}'] = hist
        if seq:
            name = f'EvoPAG_{len(results) + 1}'
            results.append((name, seq))
            print(f'{name}: {seq} ({len(seq)} aa)', flush=True)
        elif trial % 10 == 0:
            print(f'Trial {trial}: {status}; {len(results)}/{args.num_samples} accepted', flush=True)
    write_fasta(output / 'generated.fasta', results) if results else (output / 'generated.fasta').write_text('')
    write_json(output / 'assembly_history.json', histories)
    with open(output / 'generation_summary.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['trial', 'status', 'output_length', 'steps'])
        writer.writeheader()
        writer.writerows(report)
    write_json(output / 'generation_config.json', {
        'pool': args.pool, 'checkpoint': args.ckpt, 'requested': args.num_samples,
        'generated': len(results), 'trials': len(report), 'seed': args.seed,
        'min_len': min_len, 'max_len': max_len, 'two_phase_rule': 'genPep overwrite and gap filling'})
    print(f'Completed: {len(results)} / {args.num_samples} -> {output / "generated.fasta"}', flush=True)
    if len(results) < args.num_samples:
        raise RuntimeError(f'Generated only {len(results)} unique complete sequences within retry limit; inspect generation_summary.csv')
