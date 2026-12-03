### quantization_benchmark

| model | accuracy_pct | size_mb | latency_bs1_mean_ms | latency_bs1_p50_ms | latency_bs1_p95_ms | throughput_img_per_s | total_inference_s | threads | accuracy_drop_vs_fp32 | size_reduction_x | speedup_bs1_x | speedup_throughput_x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 91.71 | 44.775 | 4.864 | 4.864 | 4.888 | 613.5 | 16.3 | 4 | 0.0 | 1.0 | 1.0 | 1.0 |
| ptq | 91.56 | 11.437 | 0.414 | 0.414 | 0.419 | 3304.5 | 3.03 | 4 | 0.15 | 3.91 | 11.75 | 5.39 |
| qat | 91.75 | 11.437 | 0.413 | 0.412 | 0.419 | 3301.3 | 3.03 | 4 | -0.04 | 3.91 | 11.78 | 5.38 |

### pruning_benchmark

| model | accuracy_pct | size_mb | latency_bs1_mean_ms | latency_bs1_p50_ms | latency_bs1_p95_ms | throughput_img_per_s | total_inference_s | threads | params_M | nonzero_params_M | weight_sparsity_pct | dense_MACs_M | gzip_size_mb | accuracy_drop_vs_fp32 | size_reduction_x | speedup_bs1_x | speedup_throughput_x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 91.71 | 44.775 | 5.041 | 4.889 | 5.664 | 655.2 | 15.26 | 4 | 11.174 | 11.174 | 0.0 | 555.4 | 41.463 | 0.0 | 1.0 | 1.0 | 1.0 |
| unstructured | 91.84 | 44.778 | 4.919 | 4.915 | 4.945 | 649.5 | 15.4 | 4 | 11.174 | 2.242 | 80.0 | 555.4 | 11.743 | -0.13 | 1.0 | 1.02 | 0.99 |
| structured | 91.78 | 22.791 | 2.719 | 2.719 | 2.729 | 907.7 | 11.02 | 4 | 5.679 | 5.679 | 0.0 | 281.7 | 21.1 | -0.07 | 1.96 | 1.85 | 1.39 |

### onnx_benchmark

| onnx_model | accuracy_pct | size_mb | latency_bs1_mean_ms | throughput_img_per_s | threads |
|---|---|---|---|---|---|
| resnet18_fp32.onnx | 91.71 | 44.686 | 1.12 | 1131.6 | 4 |
| resnet18_ptq_int8.onnx | 91.68 | 11.29 | 0.329 | 4048.2 | 4 |
| resnet18_structured.onnx | 91.78 | 22.711 | 0.504 | 2170.4 | 4 |
| resnet18_unstructured.onnx | 91.84 | 44.686 | 1.142 | 1136.1 | 4 |

### unstructured_pruning_log

| iteration | sparsity_pct | acc_after_pruning | acc_after_finetune |
|---|---|---|---|
| 1 | 27.52 | 91.74 | 91.42 |
| 2 | 47.47 | 91.47 | 91.68 |
| 3 | 61.93 | 91.03 | 91.78 |
| 4 | 72.41 | 89.49 | 91.73 |
| 5 | 80.0 | 87.11 | 91.84 |

### structured_pruning_log

| epoch | loss | train_acc | test_acc |
|---|---|---|---|
| 1 | 0.23684365724523862 | 91.93108974358974 | 89.62 |
| 2 | 0.18907937558415608 | 93.54967948717949 | 89.83 |
| 3 | 0.15147315536936123 | 94.79166666666667 | 91.13 |
| 4 | 0.12041101028712896 | 96.00360576923077 | 91.76 |
| 5 | 0.10364872165119801 | 96.56850961538461 | 91.78 |
