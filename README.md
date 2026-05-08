# The Convergence Gap

This repository contains the paper-facing code, compact result summaries, figures, and PDF for:

**The Convergence Gap: Instruction-Tuned Language Models Stabilize Later in the Forward Pass**

- Paper PDF: [paper/neurips2026_main.pdf](paper/neurips2026_main.pdf)
- Paper source: [paper/PAPER_DRAFT.md](paper/PAPER_DRAFT.md)
- Artifact map: [artifact_map.json](artifact_map.json)
- Hash manifest: [MANIFEST.sha256](MANIFEST.sha256)

## Quick Reproduction

From the repository root:

```bash
python scripts/reproduce/check_convergence_gap_claims.py
```

This CPU-only check verifies paper-facing numeric claims against the committed JSON/CSV summaries. It does not rerun raw model interventions.

## What Is Included

| Claim group | Committed artifacts |
|---|---|
| Convergence gap | `results/exp09_cross_model_observational_replication`, `results/paper_synthesis/convergence_gap_reporting_tables.json`, `results/paper_synthesis/exp22_endpoint_deconfounded_table.csv`, `results/paper_synthesis/exp22_fixed_history_template_audit.json`, `results/paper_synthesis/exp22_fixed_history_pt_teacher_audit.json` |
| Matched-prefix localization | `results/exp11_matched_prefix_mlp_graft`, `results/exp14_symmetric_matched_prefix_causality`, `results/exp19_late_mlp_specificity_controls` |
| Gemma behavior-facing case study | `results/paper_synthesis/exp15_gemma_behavior_case_study.json`, `results/paper_synthesis/exp15_gemma_behavior_case_study.csv` |
| CPU checks | `scripts/reproduce/check_convergence_gap_claims.py`, `scripts/reproduce/reproduce_convergence_gap_minimal.sh` |

## Reproduction Tiers

1. **CPU claim check:** run `python scripts/reproduce/check_convergence_gap_claims.py`.
2. **Optional reporting scripts:** the included `scripts/analysis/` files document how paper-facing tables were produced from compact summaries.
3. **Full reruns:** raw interventions require model access, the full research environment, and multi-GPU hardware. They are not bundled as a one-command local rerun.

## Repository Scope

This is a clean paper-specific release repository. It intentionally excludes the broader research workspace, logs, caches, old plans, raw run directories, and unrelated experiments.

## License

Code in this repository is released under the MIT license. Upstream model and dataset licenses are documented in the paper appendix; model weights are not redistributed here.
