"""Simple, deterministic EvoPAG placement-model training."""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
from .io import read_fasta, seed_all, write_json
from .pool import load_pool
from .sampling import TargetSampler, soft_ce
from .model import EvoPAG


def train(args):
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('No CUDA GPU detected. Re-run with --allow-cpu for a much slower CPU training run.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_all(args.seed)
    targets = [s for _, s in read_fasta(args.train_fasta)]
    val_targets = [s for _, s in read_fasta(args.val_fasta)]
    if set(targets) & set(val_targets):
        raise ValueError('Train/validation sequence overlap detected')
    pool = load_pool(args.pool)
    train_sampler = TargetSampler(targets, pool['patterns'], seed=args.seed,
                                  max_pattern_len=args.max_pattern_len)
    val_sampler = TargetSampler(val_targets, pool['patterns'], seed=args.seed + 100_000,
                                max_pattern_len=args.max_pattern_len)
    val_examples = [val_sampler.sample(args.negative_fraction) for _ in range(args.val_examples)]
    model = EvoPAG(args.esm_weights, hidden=args.hidden)
    if args.init:
        model.load_portable(args.init)
    model.set_stage(args.stage, args.unfreeze_top)
    model.to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                   lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and device.type == 'cuda')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', {k: str(v) if isinstance(v, Path) else v
                                     for k, v in vars(args).items()})
    print('Device:', device, 'Train targets:', len(targets), 'Val targets:', len(val_targets),
          'Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    best, strikes, logs = float('inf'), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.esm.eval()  # ESM dropout stays off; tuned top layers still receive gradients.
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        n_batches = math.ceil(args.train_examples / args.batch_size)
        for batch_idx in range(n_batches):
            n = min(args.batch_size, args.train_examples - batch_idx * args.batch_size)
            batch = [train_sampler.sample(args.negative_fraction) for _ in range(n)]
            with torch.amp.autocast('cuda', enabled=scaler.is_enabled()):
                logits = model.forward_pairs([x['canvas'] for x in batch],
                                             [x['pattern'] for x in batch])
                loss = torch.stack([soft_ce(x, y['positions']) for x, y in zip(logits, batch)]).mean()
            # Divide by accumulation length; final partial accumulation is corrected below.
            remaining = n_batches - (batch_idx // args.accum_steps) * args.accum_steps
            group_size = min(args.accum_steps, remaining)
            scaler.scale(loss / group_size).backward()
            if (batch_idx + 1) % args.accum_steps == 0 or batch_idx + 1 == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running += loss.detach().float().item() * n
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(val_examples), args.batch_size):
                batch = val_examples[start:start + args.batch_size]
                with torch.amp.autocast('cuda', enabled=scaler.is_enabled()):
                    logits = model.forward_pairs([x['canvas'] for x in batch],
                                                 [x['pattern'] for x in batch])
                    loss = torch.stack([soft_ce(x, y['positions']) for x, y in zip(logits, batch)]).mean()
                vl += loss.item() * len(batch)
                vn += len(batch)
        tr = running / args.train_examples
        vl /= vn
        logs.append({'epoch': epoch, 'train_loss': tr, 'val_loss': vl})
        write_json(out / 'metrics.json', logs)
        print(f'Epoch {epoch}/{args.epochs}: train={tr:.5f}  val={vl:.5f}', flush=True)
        if vl < best - 1e-6:
            best, strikes = vl, 0
            torch.save(model.portable_state(args.hidden), out / 'best.pt')
            print('Saved best.pt (head and optional tuned ESM layers only)', flush=True)
        else:
            strikes += 1
            if strikes >= args.patience:
                print('Early stopping', flush=True)
                break
    print('Training complete:', out / 'best.pt', flush=True)
