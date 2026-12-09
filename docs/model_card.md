**Model owner:** Jake Desira  
**Registered model:** `arxiv-router`, version 1  
**Last updated:** 09-12-2026

## Intended use

I developed this model to assist a research team in routing arXiv papers by subject category. It scores titles and abstracts in batches and can assign multiple categories to each paper. Researchers decide which papers to read.

Its intended use is internal literature triage. It should not be used to evaluate individuals, assess research quality or make automated decisions about people.

## Model

The router uses TF-IDF features and one-vs-rest SGD classifiers with logistic loss (`log_loss`). I selected per-category decision thresholds using the validation set. Probability calibration has not been evaluated separately.

The model supports 20 categories: cs.LG, cs.AI, cs.CL, cs.CV, stat.ML, cs.IR, cs.CR, cs.RO, eess.AS, cs.CY, cs.SD, math.OC, cs.HC, eess.SP, eess.IV, cs.DC, cs.SY, stat.ME, cs.SE and cs.NE.

## Data

I used arXiv snapshot version 309, retaining papers associated with at least one of the team's four categories: cs.CL, cs.IR, cs.LG and stat.ML. The 20 target categories were selected using the training period. Only titles and abstracts enter the model as features.

| Dataset | Period | Papers |
|---|---|---:|
| Training sample | 01-07-2024 to 30-06-2025 | 30,000 |
| Validation | 01-07-2025 to 30-09-2025 | 16,271 |
| Frozen holdout | 01-10-2025 to 31-12-2025 | 17,020 |

- Training seed: 3217
- Processed dataset SHA-256: `e71be0eb20a28b1e354eab08188d6d62475e881b9c647d8aea209ac51e18098e`
- Holdout SHA-256: `af01e5c72a219fabc92834d3c904d55c5f1e3458214d40467b417e3955a151dc`

## Metrics

| Metric | Holdout result | 95% bootstrap interval |
|---|---:|---:|
| Micro-F1 | 0.7216 | 0.7185–0.7247 |
| Macro-F1 | 0.5299 | 0.5202–0.5399 |
| Top-1 baseline macro-F1 | 0.1764 | 0.1698–0.1828 |

The Top-1 baseline assigns only the highest-scoring category. The CI gate requires a macro-F1 point estimate of at least 0.500.

**Performance in the team's four main categories**

| Category | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| cs.LG | 11,962 | 0.8870 | 0.9071 | 0.8970 |
| cs.CL | 5,503 | 0.7743 | 0.8864 | 0.8266 |
| cs.IR | 947 | 0.7110 | 0.6547 | 0.6817 |
| stat.ML | 1,708 | 0.5348 | 0.6112 | 0.5705 |

The complete results for all 20 categories are available in the MLflow `category-metrics.csv` artifact. Since papers can have several categories, their support counts can overlap.

## Limitations

Performance varies considerably by category. For example, cs.LG achieved an F1 of 0.8970, while cs.NE achieved 0.2796. Researchers should be aware that relevant papers may be missed, particularly in weaker categories.

The model covers only its 20 target categories. It may struggle with unfamiliar terminology and changes in research topics.

The temporal split uses first-submission dates. These can precede public announcement, so the split cannot establish exactly which papers or revisions were publicly accessible at a historical cutoff.

## Monitoring

The implemented Prometheus and Grafana monitoring records prediction requests, failures, prediction duration and input character lengths.

My retrospective quality evaluation measures weekly macro-F1 against the snapshot's category labels and compares input-length distributions using PSI. I use July–September 2025 as the reference period, with character-count buckets of 500, 1,000, 1,500, 2,000, 3,000, 5,000, 10,000 and +∞.

My proposed operating policy is:

- Investigate input drift independently when weekly PSI reaches 0.05.
- Investigate model quality independently when weekly macro-F1 falls below 0.500.
- Consider retraining after two consecutive complete weeks below 0.500, after checking the data and available labels.

PSI measures changes in input length. Other changes, including vocabulary or topic drift, may require separate checks. Weekly quality assessment requires available reference labels.

## Rollback

The designated model maintainer is responsible for changing the `champion` alias. A candidate must pass the quality gate before promotion.

I demonstrated promotion from version 1 to version 2, followed by rollback to version 1. Version 2 uses seed 3218.

To restore version 1, run the following from the project root:

```python
import mlflow
from mlflow import MlflowClient
from research_assistant.predict import model_fingerprint

mlflow.set_tracking_uri("sqlite:///artifacts/mlflow.db")
client = MlflowClient()

client.set_registered_model_alias(
    "arxiv-router", "champion", "1"
)

selected = client.get_model_version_by_alias(
    "arxiv-router", "champion"
)

path = mlflow.artifacts.download_artifacts(
    artifact_uri=f"runs:/{selected.run_id}/router.joblib"
)

assert model_fingerprint(path) == (
    "sha256:15b0f7ac2d26b86a137f75ed0b853924628b9aa64cade8752b1f6d963635dde8"
)

print(path)
```

Use the verified model path with the prediction command's `--model` argument and repeat the smoke test. For the Docker deployment, explicitly mount the selected model or rebuild the image with it.

## Traceability

- [Project repository](https://github.com/Jake-Desira/research-assistant)
- Training commit: `7ae884e`
- Training run: `e7d4242e0a2248e592eb06e95d581aee`
- Gate evaluation run: `4b9edcb2a39640e8b1a6c2b48c3d706d`
- Monitoring run: `665e57023a0d482bbbb87e86ba779dde`
- Category evaluation run: `a5a6ff804cdc4c11996f9642c9ffc843`