# ADR 001: Router quality gate

Status: Accepted on 09-12-2026

## Decision

I use macro-F1 as the CI quality gate and per-category thresholds as the default prediction policy. After verifying the SHA-256 fingerprint of the frozen holdout, the gate passes when the macro-F1 point estimate is 0.500 or higher. The holdout contains 17,020 papers submitted from 01-10-2025 through 31-12-2025. In the configuration, `VALID_END` is the inclusive start and `TEST_END` is the exclusive end.

## Evidence and trade-off

I evaluated three decision policies on the same saved chronological router and the same frozen papers. The intervals use 1,000 bootstrap samples drawn by paper.

| Policy | Micro-F1 (95% interval) | Macro-F1 (95% interval) |
|---|---:|---:|
| Top-1 baseline | 0.6144 (0.6102–0.6183) | 0.1764 (0.1698–0.1828) |
| Global threshold | 0.7256 (0.7223–0.7287) | 0.4673 (0.4562–0.4777) |
| Per-category thresholds | 0.7216 (0.7185–0.7247) | 0.5299 (0.5202–0.5399) |

I chose macro-F1 because it gives each category equal weight. The research team uses categories to decide what to read, so I want the gate to notice performance losses across categories even when overall predictions improve. A micro-F1 gate based on the current score could allow the global threshold through: its micro-F1 is 0.0040 higher, while its macro-F1 is 0.0626 lower.

The 0.500 floor allows about 0.03 points below the reference macro-F1 of 0.5299, in line with `GATE_TOLERANCE`. It sits below the lower endpoint of the reference bootstrap interval (0.5202). I chose it as a regression tolerance based on this holdout. I will still inspect individual category scores when diagnosing a decline, because macro-F1 averages across categories.

## Verification

Both GitHub Actions runs used commit `7ae884e` and the same frozen holdout. Lint, unit tests and data validation passed in both runs. The per-category policy passed the quality gate, while the global threshold policy failed it.

| CI run | Decision policy | Macro-F1 | Gate result |
|---|---|---:|---|
| [Run #1](https://github.com/Jake-Desira/research-assistant/actions/runs/48042724854) | Per-category thresholds | 0.5299 | Pass |
| [Run #2](https://github.com/Jake-Desira/research-assistant/actions/runs/48043828620) | Global threshold | 0.4673 | Fail |

The global policy was evaluated as an alternative using the same 0.500 floor. The failure demonstrates why I chose macro-F1: the alternative's higher micro-F1 would have hidden its poorer performance averaged across categories.

- Chronological MLflow training run: `5caf8eb9dfe14ada8986e7cf2d477efc`
- MLflow evaluation run: `4b9edcb2a39640e8b1a6c2b48c3d706d`
