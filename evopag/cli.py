"""Command-line interface for EvoPAG."""
from __future__ import annotations
import argparse
from . import __version__


def make_parser():
    parser = argparse.ArgumentParser(
        prog="evopag",
        description="Evolution-inspired Peptide Assembly Grammar",
    )
    parser.add_argument("--version", action="version", version=f"EvoPAG {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # The recommended command for most users.
    d = sub.add_parser("design", help="Generate new peptides from your seed peptides")
    d.add_argument("--input", required=True, help="FASTA or CSV with a Peptides column")
    d.add_argument("--out", default="evopag_results", help="Output directory")
    d.add_argument("--num-peptides", type=int, default=10, help="Number of peptides to generate")
    d.add_argument("--esm-weights", default="auto",
                   help="'auto' downloads ESM2-650M on first use, or give a local .pt path")
    d.add_argument("--ckpt", default=None,
                   help="Optional EvoPAG checkpoint; the bundled pretrained head is used by default")
    d.add_argument("--min-pattern-len", type=int, default=1)
    d.add_argument("--max-pattern-len", type=int, default=0, help="0 means no limit")
    d.add_argument("--max-retries", type=int, default=20)
    d.add_argument("--seed", type=int, default=2025)
    d.add_argument("--allow-cpu", action="store_true",
                   help="Allow CPU inference; ESM2-650M will be much slower")

    # Advanced commands are kept for users who want to inspect or retrain the model.
    e = sub.add_parser("extract", help="Build a weighted Ladderpath Pattern Pool")
    e.add_argument("--input", required=True, help="FASTA or CSV with Peptides[,Score]")
    e.add_argument("--out", required=True)
    e.add_argument("--min-pattern-len", type=int, default=1)
    e.add_argument("--max-pattern-len", type=int, default=0, help="0 means no limit")
    e.add_argument("--lp-batch-size", type=int, default=0,
                   help="0 = one global Ladderpath; >0 = batched approximation")

    t = sub.add_parser("train", help="Train a new EvoPAG placement model")
    t.add_argument("--train-fasta", required=True)
    t.add_argument("--val-fasta", required=True)
    t.add_argument("--pool", required=True)
    t.add_argument("--esm-weights", default="auto",
                   help="'auto' downloads ESM2-650M on first use, or give a local .pt path")
    t.add_argument("--out", required=True)
    t.add_argument("--init", help="Optional previous EvoPAG checkpoint")
    t.add_argument("--stage", choices=["head", "top"], default="head")
    t.add_argument("--unfreeze-top", type=int, default=4)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch-size", type=int, default=2)
    t.add_argument("--accum-steps", type=int, default=4)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--train-examples", type=int, default=2000)
    t.add_argument("--val-examples", type=int, default=200)
    t.add_argument("--negative-fraction", type=float, default=0.20)
    t.add_argument("--max-pattern-len", type=int, default=0)
    t.add_argument("--patience", type=int, default=4)
    t.add_argument("--seed", type=int, default=2025)
    t.add_argument("--amp", action="store_true", help="Use mixed precision on CUDA")
    t.add_argument("--allow-cpu", action="store_true", help="Allow very slow CPU training")

    g = sub.add_parser("generate", help="Generate from an existing Pattern Pool")
    g.add_argument("--pool", required=True)
    g.add_argument("--ckpt", required=True)
    g.add_argument("--esm-weights", default="auto")
    g.add_argument("--out", required=True)
    g.add_argument("--num-samples", type=int, default=10)
    g.add_argument("--max-retries", type=int, default=20)
    g.add_argument("--avoid-fasta", nargs="*", default=[])
    g.add_argument("--min-len", type=int, default=0)
    g.add_argument("--max-len", type=int, default=0)
    g.add_argument("--extended", type=int, default=2)
    g.add_argument("--max-steps", type=int, default=2000)
    g.add_argument("--gap-attempts", type=int, default=2000)
    g.add_argument("--patience", type=int, default=160)
    g.add_argument("--temp-start", type=float, default=1.5)
    g.add_argument("--temp-end", type=float, default=0.5)
    g.add_argument("--hidden", type=int, default=256)
    g.add_argument("--seed", type=int, default=2025)
    g.add_argument("--allow-cpu", action="store_true")
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)

    if args.command == "design":
        if args.num_peptides < 1:
            parser.error("--num-peptides must be >= 1")
        from .design import design
        design(args)
    elif args.command == "extract":
        if args.lp_batch_size < 0:
            parser.error("--lp-batch-size must be >= 0")
        from .pool import extract_pool
        extract_pool(args.input, args.out, args.min_pattern_len,
                     args.max_pattern_len, args.lp_batch_size)
    elif args.command == "train":
        from .train import train
        train(args)
    elif args.command == "generate":
        from .generate import generate
        generate(args)


if __name__ == "__main__":
    main()
