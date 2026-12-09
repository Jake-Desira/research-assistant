**Model owner:** Jake Desira  
**Registry:** `arxiv-router`  
**Model version:** 1  
**Current alias:** `champion`

## Intended use

I developed this model to assist a research team in routing arXiv papers according to their subject categories. It accepts titles and abstracts and returns predicted categories and probabilities. The researchers retain responsibility for deciding which papers to read.

Its intended use is internal literature triage. It should not be used to evaluate individuals, assess research quality or make automated decisions about people.

## Model

The router uses TF-IDF features and one-vs-rest SGD classifiers covering 20 arXiv categories. I selected individual category thresholds using the validation set. The registered version uses seed 3217.

## Data

| Dataset | Period | Papers |
|---|---|---:|
| Training sample | 01-07-2024 to 30-06-2025 | 30,000 |
| Validation | 01-07-2025 to 30-09-2025 | 16,271 |
| Frozen holdout | 01-10-2025 to 31-12-2025 | 17,020 |

The data comes from arXiv snapshot version 309, filtered according to Task 27's sampling rules.

- Processed dataset SHA-256: `e71be0eb20a28b1e354eab08188d6d62475e881b9c647d8aea209ac51e18098e`
- Holdout SHA-256: `af01e5c72a219fabc92834d3c904d55c5f1e3458214d40467b417e3955a151dc`

## Metrics

| Metric | Holdout result | 95% bootstrap interval |
|---|---:|---:|
| Micro-F1 | 0.7216 | 0.7185–0.7247 |
| Macro-F1 | 0.5299 | 0.5202–0.5399 |
| Top-1 baseline macro-F1 | 0.1764 | 0.1698–0.1828 |

I selected macro-F1 as the quality gate because each category contributes equally to the score. The minimum permitted score is 0.500.

## Limitations

- The model can assign incorrect categories or miss relevant ones.
- It only uses titles and abstracts.
- Performance may vary across categories, especially those with fewer examples.
- Changes in terminology, research topics or category distributions may reduce future performance.
- Submission dates and publicly available versions of papers can differ.

## Monitoring

I monitor prediction requests, failures, latency and input character lengths through Prometheus and Grafana. My retrospective evaluation also compares weekly input-length PSI with macro-F1.

My proposed operating policy is to investigate PSI at or above 0.05 and macro-F1 below 0.500. Two consecutive complete weeks below the quality threshold would trigger consideration of retraining.

## Rollback

The designated model maintainer is responsible for moving the champion alias. Candidate versions must pass the frozen holdout gate before promotion.

I demonstrated a rollback from version 1 to version 2 and back to version 1, verifying that the original model fingerprint was restored. Batch prediction must load the model selected by the alias. An existing image containing a baked-in model must be updated separately.

## Traceability

- Training run: `e7d4242e0a2248e592eb06e95d581aee`
- Training commit: `7ae884e`
- Gate evaluation run: `4b9edcb2a39640e8b1a6c2b48c3d706d`
- Monitoring run: `665e57023a0d482bbbb87e86ba779dde`