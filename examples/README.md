# EvoPAG example

Run from the repository root:

```bash
bash examples/run_example.sh
```

The first run may download ESM2-650M automatically.

If you already downloaded ESM2-650M:

```bash
bash examples/run_example.sh \
  --esm-weights /path/to/esm2_t33_650M_UR50D.pt
```

The example seed sequences are demonstration inputs only. They are not claims of biological activity.
