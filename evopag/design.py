"""Simple end-to-end peptide design for first-time EvoPAG users."""
from __future__ import annotations
from argparse import Namespace
from pathlib import Path

from .generate import generate
from .io import write_fasta
from .pool import extract_pool, load_parent_sequences


def default_checkpoint() -> Path:
    """Return the pretrained placement head shipped with EvoPAG."""
    return Path(__file__).resolve().parent / "checkpoints" / "evopag_head_dbaasp_v0.1.0.pt"


def design(args):
    """Run Pattern extraction and peptide generation in one command.

    The scientific algorithm is unchanged. This function only connects the existing
    `extract` and `generate` steps so a new user does not need to manage intermediate
    files by hand.
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Keep a FASTA copy of the user's input sequences for reproducibility and for
    # exact-duplicate rejection during generation.
    parents, _scores = load_parent_sequences(args.input)
    input_fasta = out / "input_peptides.fasta"
    write_fasta(input_fasta, [(f"seed_{i+1}", seq) for i, seq in enumerate(parents)])

    # Step 1: build the Ladderpath-based weighted Pattern Pool.
    pool_dir = out / "pattern_pool"
    extract_pool(
        args.input,
        pool_dir,
        min_len=args.min_pattern_len,
        max_len=args.max_pattern_len,
        batch_size=0,
    )

    # Step 2: reuse the already validated generation code with user-friendly defaults.
    gen_args = Namespace(
        pool=str(pool_dir / "pattern_pool.json"),
        ckpt=str(args.ckpt or default_checkpoint()),
        esm_weights=args.esm_weights,
        out=str(out),
        num_samples=args.num_peptides,
        max_retries=args.max_retries,
        avoid_fasta=[str(input_fasta)],
        min_len=0,
        max_len=0,
        extended=2,
        max_steps=2000,
        gap_attempts=2000,
        patience=160,
        temp_start=1.5,
        temp_end=0.5,
        hidden=256,
        seed=args.seed,
        allow_cpu=args.allow_cpu,
    )
    generate(gen_args)

    print("\nEvoPAG design complete.")
    print(f"Generated FASTA: {out / 'generated.fasta'}")
    print(f"Run summary:      {out / 'generation_summary.csv'}")
    print(f"Pattern Pool:     {pool_dir / 'pattern_pool.json'}")
