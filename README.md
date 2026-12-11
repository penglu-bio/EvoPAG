# EvoPAG

**EvoPAG (Evolution-inspired Peptide Assembly Grammar)** generates new peptide sequences from user-provided seed peptides.

EvoPAG combines:

1. **Ladderpath** to find reusable sequence patterns.
2. **ESM2-650M** to read peptide sequence context.
3. An EvoPAG **placement model** to choose where a sampled pattern should be placed.
4. An overwrite assembly rule to build a complete peptide.

```text
Seed peptides
     ↓
Ladderpath patterns
     ↓
Weighted pattern sampling
     ↓
ESM2 + EvoPAG placement model
     ↓
Overwrite assembly
     ↓
New peptide sequences
```

> EvoPAG generates sequences. It does **not** predict or guarantee biological activity. Generated peptides should be evaluated independently before biological use.

## 1. Installation

EvoPAG was tested with **Python 3.10**. An NVIDIA GPU is strongly recommended for ESM2-650M.

Run the commands below **one section at a time**. If one step fails, stop and fix it before continuing.

### Step 1 — Create a clean Python environment

```bash
conda create -n evopag python=3.10 -y
conda activate evopag
```

Check that the new environment is active:

```bash
python --version
which python
```

### Step 2 — Get EvoPAG

```bash
git clone https://github.com/penglu-bio/EvoPAG.git
cd EvoPAG
```

For a downloaded ZIP, unzip it and enter the `EvoPAG` folder instead.

### Step 3 — Install EvoPAG and its dependencies

```bash
python -m pip install -e . --no-build-isolation
```

This installs EvoPAG, `fair-esm`, NumPy, PyTorch, and the pinned `lppack` dependency.

`--no-build-isolation` avoids creating a second temporary build environment. The current Python environment must already contain `setuptools` and `wheel`; normal Conda environments do.

### Step 4 — Check the installation

```bash
evopag --version
```

For this release candidate, the expected output is:

```text
EvoPAG 0.1.0rc2
```

Then check the main dependencies:

```bash
python -c "import torch, esm, lppack, evopag; print('EvoPAG', evopag.__version__); print('CUDA', torch.cuda.is_available())"
```

If you have an NVIDIA GPU but `CUDA` prints `False`, install a CUDA-enabled PyTorch build for your computer from the official PyTorch installation page.

### If installation fails

- **`conda create` cannot connect:** this is a Conda/network problem. Do not continue with an old environment. Fix the network or channel first, then rerun Step 1.
- **`pip` cannot connect:** the package index or network is unavailable. Do not continue until the install command succeeds.
- **`evopag design` is not recognized:** run `evopag --version`. If it does not print the expected version, you are using an older EvoPAG installation.

### Installing on an offline or managed server

If PyTorch, `fair-esm`, `lppack`, NumPy, `setuptools`, and `wheel` are already installed in your environment, install only the local EvoPAG code:

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

This command does not try to download EvoPAG dependencies.

## 2. ESM2-650M

EvoPAG uses the official **ESM2 t33 650M** model.

By default, `fair-esm` downloads the model on the first EvoPAG run. The model file is about 2.6 GB and is cached by PyTorch. The official ESM repository documents the same automatic download behavior.

If the machine cannot download model files, download these two official files on another machine and keep them in the same folder:

```bash
wget https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt
wget https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t33_650M_UR50D-contact-regression.pt
```

Then pass the local model path:

```bash
--esm-weights /path/to/esm2_t33_650M_UR50D.pt
```

## 3. Quick example

A small example is included in `examples/seed_peptides.csv`.

Run:

```bash
bash examples/run_example.sh
```

This runs:

```bash
evopag design \
  --input examples/seed_peptides.csv \
  --out example_output \
  --num-peptides 5
```

If you already have local ESM2 files:

```bash
bash examples/run_example.sh \
  --esm-weights /path/to/esm2_t33_650M_UR50D.pt
```

The main output is:

```text
example_output/generated.fasta
```

EvoPAG also saves the Pattern Pool, generation settings, and assembly history so the run can be inspected later.

## 4. Use your own peptides

The easiest input is CSV:

```csv
Peptides,Score
KLLKLLKLL,100
RLGKLLKWK,100
GKWKLFKKI,100
```

`Score` controls the parent contribution to pattern sampling. If you do not have a score, omit the column:

```csv
Peptides
KLLKLLKLL
RLGKLLKWK
GKWKLFKKI
```

EvoPAG then uses `Score = 100` for every seed peptide.

Input requirements:

- uppercase sequences;
- standard 20 amino acids only;
- sequence length at least 2;
- no exact duplicate seed sequences.

Generate 10 peptides:

```bash
evopag design \
  --input my_peptides.csv \
  --out my_results \
  --num-peptides 10
```

FASTA input is also supported:

```bash
evopag design \
  --input my_peptides.fasta \
  --out my_results \
  --num-peptides 10
```

FASTA inputs use equal parent scores of 100.

## 5. What does EvoPAG do?

EvoPAG makes two separate decisions.

**Pattern sampling** uses:

```text
weight = parent score × POM multiplicity × pattern length
```

**Pattern placement** is predicted by ESM2 plus the pretrained EvoPAG placement model.

A pattern may overwrite a window only if that window still contains at least one empty position.

Example:

```text
Current canvas:  --AB-
Pattern:          ACD
Start position:     1
Covered window:    -AB
Result:           -ACD-
```

The write is allowed because the covered window contains `-`.

If another pattern tries to overwrite `AC`, the write is rejected because that window has no empty position.

See [`docs/ALGORITHM.md`](docs/ALGORITHM.md) for the full algorithm.

## 6. Pretrained EvoPAG placement model

The package includes:

```text
evopag/checkpoints/evopag_head_dbaasp_v0.1.0.pt
```

Training summary:

- 7,661 training peptide sequences;
- 851 validation peptide sequences;
- 11,768 Ladderpath patterns in the training Pattern Pool;
- encoder: ESM2 t33 650M;
- ESM2 frozen during training;
- 2,006,019 trainable EvoPAG parameters;
- 10 training epochs.

This checkpoint predicts **pattern placement**. It is not an antimicrobial-activity predictor.

## 7. Advanced commands

Most users only need `evopag design`.

Build a Pattern Pool:

```bash
evopag extract --input seed_peptides.csv --out my_pool
```

Generate from an existing Pattern Pool:

```bash
evopag generate \
  --pool my_pool/pattern_pool.json \
  --ckpt evopag/checkpoints/evopag_head_dbaasp_v0.1.0.pt \
  --out my_results
```

Train a new placement model:

```bash
evopag extract --input train.fasta --out training_pool

evopag train \
  --train-fasta train.fasta \
  --val-fasta val.fasta \
  --pool training_pool/pattern_pool.json \
  --out my_model \
  --epochs 10 \
  --amp
```

## 8. Tests

CPU tests:

```bash
python -m pip install -e ".[test]" --no-build-isolation
pytest -q tests -m "not gpu"
```

The real ESM2 GPU test requires CUDA and a local ESM2 checkpoint:

```bash
ESM_WEIGHTS=/path/to/esm2_t33_650M_UR50D.pt pytest -q tests/test_gpu.py -m gpu
```

## 9. Notes

- EvoPAG generates complete standard-amino-acid peptide sequences.
- “Novel” means the program rejects exact duplicates of the input seeds and previously accepted outputs during that run.
- It does not guarantee low similarity to all known peptide databases.
- Biological activity requires independent validation.

## 10. Citation and upstream software

If you use EvoPAG, please cite this repository and the upstream methods used by EvoPAG.

**Ladderpath / lppack**  
https://github.com/yuernestliu/lppack

**ESM / ESM2**  
Lin Z. et al. *Evolutionary-scale prediction of atomic-level protein structure with a language model*. Science (2023).  
https://github.com/facebookresearch/esm

EvoPAG is released under the MIT License. Upstream software and model weights retain their own licenses and citation requirements.
