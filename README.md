# The Convergence Gap

**Instruction-Tuned Language Models Stabilize Later in the Forward Pass**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Language models can change their next-token prediction throughout the forward pass. This paper studies when that prediction settles. Across six pretrained/instruction-tuned checkpoint pairs, instruction-tuned models remain farther from their own final predictions later into the network, and late MLP windows are the strongest tested intervention point on that delay.

- [Read the repository PDF](paper/paper.pdf)
- [Read the paper source](paper/PAPER_DRAFT.md)
- [Reproduce the reported numbers](REPRODUCIBILITY.md)
- [Inspect the claim-to-artifact map](artifact_map.json)

![Convergence-gap curves across depth](paper/figures/L2_mean_kl_per_layer_tuned_aaf59ba5.png)

## The Diagnostic

For each layer, we decode a next-token distribution and compare it with the model's own final distribution. The **convergence gap** is large when an intermediate layer is still far from the prediction that the model eventually outputs.

```mermaid
flowchart LR
    H["fixed token history"] --> L1["early layer distribution"]
    H --> LK["intermediate layer distribution"]
    H --> LF["final distribution"]
    L1 --> D1["distance to final"]
    LK --> DK["distance to final"]
    LF --> D0["zero endpoint distance"]
    D1 --> C["convergence-gap curve"]
    DK --> C
    D0 --> C
```

This measures prediction dynamics, not whether one model is more correct than another.

## Main Findings

| Test | Result |
|---|---|
| Breadth | Instruction-tuned checkpoints stabilize later across six paired model families. |
| Endpoint matching | The late gap remains `+0.425` nats with raw readouts and `+0.762` with tuned readouts. |
| Endpoint-free checks | Adjacent-layer JS and future top-1 changes give the same qualitative result. |
| Late MLP graft | Putting instruction-tuned late MLPs into pretrained hosts increases the late gap by about `+0.34` nats. |
| Mirrored late MLP swap | Putting pretrained late MLPs into instruction-tuned hosts reduces it by about `-0.51` nats. |
| Matched random control | A true late intervention gives `+0.327` nats versus `+0.003` for the random perturbation. |

Fixed-history replay preserves the effect under native chat formatting, so the headline is not just a rollout-length or template-selection artifact. A preselected Gemma case study supplies behavior-facing evidence for the same late swap, but it is not presented as a broad benchmark claim.

![Late MLP graft and swap localization](paper/figures/exp13_full_causal_main_eec88e69.png)

## Quick Reproduction

```bash
python scripts/reproduce/check_convergence_gap_claims.py
```

Expected result:

```text
All 116 convergence-gap claims passed.
```

The checker runs on CPU against the committed JSON and CSV summaries. It does not rerun model inference.

## Repository Layout

| Path | Contents |
|---|---|
| `paper/` | Public PDF, Markdown manuscript, and paper figures |
| `results/` | Compact paper-facing summaries and plots |
| `scripts/reproduce/` | Deterministic claim checker |
| `scripts/analysis/` | Reporting and robustness-analysis scripts |
| `scripts/run/` | Remote-run entrypoints retained for provenance |
| `artifact_map.json` | Claim-to-artifact index |

## Scope

The paper studies layerwise next-token stabilization under matched or replayed histories. It does not claim a full mechanism for instruction following, a universal steering direction, or average completion-level behavior. It is intentionally separate from the cross-patching paper, which asks whether a learned late effect works on another checkpoint's earlier state.

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff).

## License

Paper-facing code is released under the [MIT License](LICENSE). Model weights are not redistributed.
