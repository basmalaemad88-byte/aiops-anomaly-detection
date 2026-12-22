# AIOps Anomaly Detection: RNN vs LSTM vs GRU

Anomaly detection on machine temperature data from the Numenta Anomaly Benchmark
(Kaggle: boltzmannbrain/nab). Each model predicts the next reading,
and large prediction errors are flagged as anomalies.

## Results (window = 10, epochs = 10)

| Model | loss | val_loss | Time (s) | Anomalies |
|---|---|---|---|---|
| RNN  | 0.0078 | 0.0074 | 10.7 | 148 |
| LSTM | 0.0075 | 0.0072 | 17.2 | 140 |
| GRU  | 0.0072 | 0.0068 | 18.5 | 141 |

GRU had the lowest validation loss; RNN was the fastest.
