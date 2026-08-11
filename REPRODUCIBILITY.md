# Reproducibility

## CPU Claim Check

Run from the repository root:

```bash
python scripts/reproduce/check_convergence_gap_claims.py
```

Expected final line:

```text
All 116 convergence-gap claims passed.
```

The checker reads committed JSON and CSV summaries and verifies the reported convergence-gap, endpoint-matching, fixed-history, intervention, random-control, robustness, and Gemma case-study values.

## Minimal Wrapper

```bash
bash scripts/reproduce/reproduce_convergence_gap_minimal.sh
```

This wrapper runs the same CPU-supported verification from the repository root.

## Evidence Map

| Claim group | Compact artifacts |
|---|---|
| Convergence-gap curves | `results/exp09_cross_model_observational_replication/` |
| Endpoint-matched and endpoint-free controls | `results/paper_synthesis/exp22_endpoint_deconfounded_table.csv` |
| Fixed-history native-template replay | `results/paper_synthesis/exp22_fixed_history_template_audit.json` |
| Reverse-history stress test | `results/paper_synthesis/exp22_fixed_history_pt_teacher_audit.json` |
| Late MLP graft | `results/exp11_matched_prefix_mlp_graft/` |
| Mirrored late MLP swap | `results/exp14_symmetric_matched_prefix_causality/` |
| Matched random control | `results/exp19_late_mlp_specificity_controls/` |
| Boundary robustness | `results/paper_synthesis/exp55_late_window_robustness.json` |
| Gemma behavior-facing case study | `results/paper_synthesis/exp15_gemma_behavior_case_study.json` |

## Full Reruns

Full intervention reruns require gated model access and A100/H100-class GPUs. The analysis and remote-run scripts are included for provenance, but the supported lightweight reproduction path is the committed-summary checker.

Model weights, activation caches, trained tuned-lens probes, and raw multi-gigabyte traces are not included in this compact repository.

## Integrity

```bash
shasum -a 256 -c MANIFEST.sha256
```
