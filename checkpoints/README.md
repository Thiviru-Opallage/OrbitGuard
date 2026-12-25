# Release checkpoints

The bundled PyTorch CPU checkpoints cover two original-format Telemanom streams. Each directory includes the configuration, per-method results, and model version in `evaluation.json`. Both models are stored together in `detector.pt`.

| Mission | Channel | Held-out samples | Best event F1 | Method | Point F1 for that method |
| --- | --- | ---: | ---: | --- | ---: |
| SMAP | P-1 | 8,505 | 0.211 | LSTM autoencoder | 0.013 |
| Curiosity (MSL) | M-1 | 2,277 | 0.667 | LSTM autoencoder | 0.007 |

On P-1, the autoencoder matched two of three labelled events across 16 alerts. On M-1 it matched the sole labelled event across two alerts. The low point F1 indicates that the alert flags captured very little of the duration of labelled events. These two streams do not establish mission-wide performance.

The release run used Python 3.13.13, PyTorch 2.16.0 CPU, scikit-learn 1.10.0, and NumPy 2.5.5. Reproduce with `orbitguard train --channels P-1 M-1 --config configs/default.json`. See the [benchmark methodology](../docs/methodology.md) for split, scoring, matching, and latency definitions.

