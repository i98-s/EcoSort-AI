# Baseline (MobileNetV2, first full run, Colab T4)

Best epoch by validation Macro-F1: 24

| val accuracy | val Macro-F1 | val loss |
|---|---|---|
| 0.9733 | 0.9683 | 0.1306 |

These are validation figures, used for checkpoint selection. Test has not been evaluated.

Imbalance: class weights (chosen over oversampling so the small trash class is not repeated).
