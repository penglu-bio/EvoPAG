"""Public-release tests for simple user-facing inputs and CLI defaults."""
from pathlib import Path
from evopag.cli import make_parser
from evopag.pool import load_parent_sequences


def test_csv_score_is_optional(tmp_path):
    path = tmp_path / "seeds.csv"
    path.write_text("Peptides\nACDACD\nGHACD\n", encoding="utf-8")
    seqs, scores = load_parent_sequences(path)
    assert seqs == ["ACDACD", "GHACD"]
    assert scores == [100.0, 100.0]


def test_design_cli_has_beginner_defaults():
    args = make_parser().parse_args([
        "design", "--input", "seeds.csv", "--num-peptides", "5"
    ])
    assert args.command == "design"
    assert args.out == "evopag_results"
    assert args.esm_weights == "auto"
    assert args.ckpt is None
    assert args.num_peptides == 5


def test_design_connects_extract_and_generate(tmp_path, monkeypatch):
    from argparse import Namespace
    import evopag.design as design_module

    source = tmp_path / "seeds.csv"
    source.write_text("Peptides\nACDACD\nGHACD\n", encoding="utf-8")
    calls = {}

    def fake_extract(input_path, out_dir, min_len, max_len, batch_size):
        calls["extract"] = (str(input_path), str(out_dir), min_len, max_len, batch_size)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "pattern_pool.json").write_text("{}", encoding="utf-8")

    def fake_generate(args):
        calls["generate"] = args
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "generated.fasta").write_text(">EvoPAG_1\nACDGH\n", encoding="utf-8")

    monkeypatch.setattr(design_module, "extract_pool", fake_extract)
    monkeypatch.setattr(design_module, "generate", fake_generate)

    args = Namespace(
        input=str(source), out=str(tmp_path / "out"), num_peptides=1,
        esm_weights="auto", ckpt=None, min_pattern_len=1,
        max_pattern_len=0, max_retries=20, seed=2025, allow_cpu=True,
    )
    design_module.design(args)

    assert calls["extract"][4] == 0
    assert calls["generate"].num_samples == 1
    assert calls["generate"].avoid_fasta
    assert (tmp_path / "out" / "input_peptides.fasta").is_file()


def test_public_version_is_release_candidate():
    import evopag
    assert evopag.__version__ == "0.1.0rc2"
