# Benchmark methodology

## Data and split

A stream has one anonymized telemetry target in column zero and encoded command features in subsequent columns. Each channel has its own model. Streams lack shared mission timestamps, so OrbitGuard keeps each stream on its original integer sample index and never joins unrelated sensors by row number. Annotations are inclusive intervals in the official test arrays.

OrbitGuard assigns the first 80% of the official train split to fitting and the final 20% to validation by default. Feature medians and interquartile ranges come from fitting data. Standard deviation is the fallback for nonconstant columns with zero interquartile range. Missing values are forward-filled within a partition, with training medians as initialization. Missing target samples have no anomaly score. Held-out inference resets state at the official train/test boundary and uses its first window as warm-up.

The publisher scaled the released telemetry using test-set extrema before publication. OrbitGuard's train-only median and scale cancel the upstream affine transform on nonconstant columns, subject to finite precision. Degenerate columns can retain dependence on the publisher's scale. The released observations lack physical units and absolute timestamps, which prevents recovering a wholly upstream-independent benchmark. [Telemanom data description](https://github.com/khundman/telemanom#raw-experiment-data)

## Models and alerts

- The forecaster encodes the preceding window with an LSTM and predicts the next target value. The score is squared error in normalized units.
- The autoencoder passes a window ending at the current sample through a recurrent encoder and decoder. Its score is the mean squared residual of the observed features at the final sample.
- Baselines use target median absolute deviation, Isolation Forest over the multivariate observation, and a last-value persistence forecast.
- The best neural checkpoint by validation loss is retained. The validation tail alone establishes each method's quantile floor and initializes its rolling background threshold. Held-out rows enter the background only after scoring and only when their score is at or below the preceding threshold.
- An alert confirms on the configured consecutive exceedance count. Subsequent exceedances within the configured gap extend the event. Severity derives from the score-to-threshold ratio. Group onset can precede confirmation.

This is unsupervised model fitting using the official train split as the reference for nominal behavior. Training and threshold calibration do not consume test annotations. Compare hyperparameter choices on validation or a separate development set if extending the benchmark.

## Metrics

Point precision, recall and F1 use the causal confirmed-alert flags. Warm-up and missing target observations are excluded from point metrics. False alarm rate is false positive samples divided by scored normal samples. The PR summary uses average precision over the score-to-threshold ratio. Event metrics use maximum one-to-one matching with the expert intervals, preferring lower detection latency among equal match counts. An event can match when its confirmed span intersects the label. Confirmation latency is measured in samples from the annotated start, with a minimum of zero for an alert already active at onset. Event metrics retain every labelled interval, including intervals in warm-up. A missing PR or latency value indicates that the required positives or event matches were absent.

Treat the shipped two-channel run as a reproducible example. Results can differ across channels, packages, and hardware. The autoencoder feature breakdown assigns residual shares. For the forecaster, each feature history is replaced with its training median in a separate pass. The displayed shares summarize absolute changes in the target residual. Correlated features and interactions can change these attributions. Mechanical causes require independent evidence.

