# Verified baseline evaluation

![Verified model evaluation](../assets/verified-baseline-evaluation.svg)

Source revision: `7ad23ee`. [Recorded Ubuntu CI job](https://github.com/amirnasresfahani01/titanic-ml-project/actions/runs/47938985561/job/147047144297).

| Metric | Majority baseline | Logistic regression |
| --- | ---: | ---: |
| CV accuracy | 0.6166 | 0.8020 |
| CV F1 | 0.0000 | 0.7301 |
| Test accuracy | 0.6145 | 0.8045 |
| Test F1 | 0.0000 | 0.7244 |

Logistic regression increased held-out accuracy by 19.00 percentage points relative to the majority baseline. Positive-class F1 increased from 0 to 0.7244. The majority classifier predicts no positive cases in this split. These results do not establish prospective generalization.

The figure is based on the rounded metrics already recorded in the README from the cited CI job, not a new training run. Cross-validation used training-only preprocessing and the held-out split was excluded. See the README for the full protocol and limitations.
