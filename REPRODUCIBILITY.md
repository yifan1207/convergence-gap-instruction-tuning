# Reproducibility

## Minimal CPU Check

```bash
python scripts/reproduce/check_convergence_gap_claims.py
```

The checker reads committed JSON/CSV summaries and verifies the paper-facing numeric claims.

## Optional Checks

```bash
bash scripts/reproduce/reproduce_convergence_gap_minimal.sh
```

This wrapper runs the CPU claim checker from the repository root.

## Full Reruns

Full raw intervention reruns are not bundled in this release repository. They require model access, large model checkpoints, and multi-GPU hardware. The included analysis and run scripts document provenance, but the CPU checker is the supported minimal reproduction path.

## Manifest

Use the committed manifest to verify file integrity:

```bash
shasum -a 256 -c MANIFEST.sha256
```
