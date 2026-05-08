# The Convergence Gap

This repository is the clean release for the paper:

**The Convergence Gap: Instruction-Tuned Language Models Stabilize Later in the Forward Pass**

The paper studies when a model settles on its final next-token prediction inside the forward pass. We decode each layer's next-token distribution and measure how far it is from the model's own final distribution. Instruction-tuned checkpoints tend to remain farther from their final prediction later into the stack, and matched-prefix interventions identify late MLP windows as the strongest tested bidirectional handle on that delay.

- Read the paper: [paper/paper.pdf](paper/paper.pdf)
- Markdown source: [paper/PAPER_DRAFT.md](paper/PAPER_DRAFT.md)
- Claim-to-artifact map: [artifact_map.json](artifact_map.json)
- File hash manifest: [MANIFEST.sha256](MANIFEST.sha256)

## Core Diagnostic

```mermaid
flowchart LR
    H["matched history"] --> L1["layer 1 decoded distribution"]
    H --> L2["layer k decoded distribution"]
    H --> LF["final distribution"]
    L1 --> G1["distance to final prediction"]
    L2 --> G2["distance to final prediction"]
    LF --> G0["zero endpoint distance"]
    G1 --> Curve["convergence-gap curve through depth"]
    G2 --> Curve
    G0 --> Curve
```

The convergence gap is large when the intermediate layer is still far from the prediction that the model eventually outputs.

## Intervention Picture

```mermaid
flowchart LR
    PT["PT host"] --> Graft["graft IT late MLP window"]
    IT["IT host"] --> Swap["swap in PT late MLP window"]
    Graft --> Delay["late gap increases"]
    Swap --> Collapse["late gap decreases"]
    Random["matched random perturbation"] --> Null["near-zero control effect"]
```

## Main Result

Across paired pretrained and instruction-tuned checkpoints, instruction-tuned models stabilize later under layerwise next-token readouts. Endpoint-matched and endpoint-free controls preserve the gap. Late MLP graft/swap experiments provide the strongest tested handle on delayed stabilization, while matched random perturbations do not reproduce the effect.

## Repository Layout

| Path | Purpose |
|---|---|
| `paper/` | Paper PDF, Markdown source, and paper figures |
| `scripts/reproduce/` | CPU claim checker and minimal reproduction wrapper |
| `scripts/analysis/` | Scripts used to build paper-facing summary tables |
| `scripts/run/` | Remote multi-GPU run entrypoints for provenance |
| `results/` | Compact JSON/CSV summaries and figures needed by the claim checker |

## Quick Reproduction

```bash
python scripts/reproduce/check_convergence_gap_claims.py
```

This CPU-only command verifies the paper-facing numerical claims against the committed summaries. It does not rerun raw model interventions.

## Reproduction Levels

1. **Claim check:** run `python scripts/reproduce/check_convergence_gap_claims.py`.
2. **Reporting scripts:** use `scripts/analysis/` to inspect how compact tables were synthesized.
3. **Full reruns:** raw interventions require model access, the full research environment, and multi-GPU hardware. They are intentionally outside this compact release.

## Artifact Groups

| Claim group | Root artifacts |
|---|---|
| Convergence gap | `results/exp09_cross_model_observational_replication`, `results/paper_synthesis/convergence_gap_reporting_tables.json`, `results/paper_synthesis/exp22_endpoint_deconfounded_table.csv` |
| Fixed-history controls | `results/paper_synthesis/exp22_fixed_history_template_audit.json`, `results/paper_synthesis/exp22_fixed_history_pt_teacher_audit.json` |
| Matched-prefix localization | `results/exp11_matched_prefix_mlp_graft`, `results/exp14_symmetric_matched_prefix_causality`, `results/exp19_late_mlp_specificity_controls` |
| Gemma behavior-facing case study | `results/paper_synthesis/exp15_gemma_behavior_case_study.json`, `results/paper_synthesis/exp15_gemma_behavior_case_study.csv` |

## Integrity Check

```bash
shasum -a 256 -c MANIFEST.sha256
```

## License

Code in this repository is released under the MIT license. Model weights are not redistributed. Upstream model and dataset licenses are documented in the paper.
