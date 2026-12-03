# Assignment 3 - Edge Computing & Intelligent Systems
**Abdul Sami Khan - 22i-2062** | Model optimisation pipeline: PTQ, QAT, unstructured and structured pruning, ONNX deployment (ResNet-18, CIFAR-10)

## 1. Experimental setup
- **Training GPU:** NVIDIA RTX 5090 (32 GB). **CPU used for all INT8 / latency benchmarks:** AMD Ryzen 9 9950X3D, 4 threads, batch size 1 for latency.
- **Software:** PyTorch 2.11.0+cu128, ONNX Runtime 1.32.0, quantization backend `fbgemm` (x86), fixed seed.
- **Epoch budget (time-limited run):** baseline 12, QAT 3, unstructured pruning 5 iterations x 1 fine-tune epoch, structured fine-tune 5. The scripts default to 30 / 10 / 3 / 15 (`run_all.sh`); the shortened commands actually run are in `fast.sh`. The log is `results/run_log.txt`.

## 2. Baseline (Question 1, step 1)
CIFAR-style ResNet-18 (3x3 stem, no max-pool, 11.17 M params), SGD + Nesterov, OneCycle LR 0.1, crop + flip augmentation, 12 epochs. **FP32 test accuracy: 91.71 %.** Checkpoint `checkpoints/resnet18_fp32.pth`, script `train_baseline.py`.

## 3. Quantization (Question 1)
**PTQ** (`ptq.py`): fuse Conv+BN(+ReLU), configure `fbgemm` qconfig, calibrate on 1000 training images, `convert()` to INT8, save TorchScript `resnet18_ptq_int8.pt`.
**QAT** (`qat.py`): start from FP32 weights, `fuse_modules_qat`, `prepare_qat` (FakeQuantize), 3 epochs SGD lr 0.01 cosine (BN stats frozen after 40 %, observers after 60 %), `convert()`, save `resnet18_qat_int8.pt`.

| Model | Acc % | Size MB | Latency bs1 ms | Throughput img/s | Size reduction | Speed-up (bs1) |
|---|---|---|---|---|---|---|
| FP32 | 91.71 | 44.78 | 4.864 | 613.5 | 1.0x | 1.0x |
| PTQ-INT8 | 91.56 | 11.44 | 0.414 | 3304.5 | 3.91x | 11.75x |
| QAT-INT8 | 91.75 | 11.44 | 0.413 | 3301.3 | 3.91x | 11.78x |

**Discussion.** PTQ lost only 0.15 pt because ResNet-18 on CIFAR-10 is robust to 8-bit rounding with a good calibration set. QAT recovered it fully (+0.04 vs FP32) because the weights adapt to the rounding noise during fine-tuning. Both are ~3.9x smaller (32-bit -> 8-bit weights) and 11x faster at batch 1 on CPU, from fused ops and INT8 `fbgemm` kernels. PTQ and QAT have identical speed because they produce the same INT8 graph; QAT only changes the weight values. Per-image predictions for all three models are in `results/quantization_predictions.csv`.

## 4. Pruning (Question 2)
**4.1 Unstructured** (`prune_unstructured.py`): global L1 magnitude pruning over all Conv2d/Linear weights, 5 iterations (27.5 -> 47.5 -> 61.9 -> 72.4 -> 80 % sparsity), fine-tune after each, then `prune.remove` makes the masks permanent. Final 80 % sparsity at 91.84 % accuracy (log: `results/unstructured_pruning_log.csv`).

| Iteration | Sparsity % | Acc after pruning | Acc after fine-tune |
|---|---|---|---|
| 1 | 27.52 | 91.74 | 91.42 |
| 2 | 47.47 | 91.47 | 91.68 |
| 3 | 61.93 | 91.03 | 91.78 |
| 4 | 72.41 | 89.49 | 91.73 |
| 5 | 80.00 | 87.11 | 91.84 |

**4.2 Structured** (`prune_structured.py`): L1 filter importance in each block's `conv1`; removing filter k also removes `bn1[k]` and the matching `conv2` input channel, so tensor shapes stay valid. The smaller ResNet-18 is rebuilt (mid channels 64/128/256/512 -> 32/64/128/256; residual widths unchanged so skip additions remain valid). Equivalence check: max |logit diff| between the masked and the rebuilt network = 9.5e-07. Accuracy right after pruning was 28.5 %; 5 fine-tune epochs recovered it to 91.78 %.

| Model | Acc % | Params M | Non-zero M | Sparsity % | MACs M | Size MB | gzip MB | Latency bs1 ms | Throughput img/s |
|---|---|---|---|---|---|---|---|---|---|
| Original | 91.71 | 11.17 | 11.17 | 0 | 555.4 | 44.78 | 41.46 | 5.041 | 655.2 |
| Unstructured | 91.84 | 11.17 | 2.24 | 80.0 | 555.4 | 44.78 | 11.74 | 4.919 | 649.5 |
| Structured | 91.78 | 5.68 | 5.68 | 0 | 281.7 | 22.79 | 21.10 | 2.719 | 907.7 |

**Discussion.** Unstructured pruning reaches 80 % sparsity with no accuracy loss and a 3.5x smaller gzip size, but zeros stored in dense tensors give no CPU speed-up (1.02x). Structured pruning removes whole channels, so params, MACs and file size are all about halved and latency improves 1.85x, with the same accuracy after fine-tuning. For edge CPUs without sparse kernels, structured pruning is the one that actually reduces compute.

## 5. ONNX deployment (`export_onnx.py`, `onnx_inference.py`)
FP32, unstructured and structured models are exported directly; the INT8 ONNX comes from ONNX Runtime static quantization of the FP32 graph. The QAT model is saved as TorchScript INT8; its QDQ ONNX export is skipped by PyTorch (`fused_moving_avg_obs_fake_quant` is unsupported in ONNX opset 13).

| ONNX model | Acc % | Size MB | Latency bs1 ms | Throughput img/s |
|---|---|---|---|---|
| resnet18_fp32.onnx | 91.71 | 44.69 | 1.120 | 1131.6 |
| resnet18_ptq_int8.onnx | 91.68 | 11.29 | 0.329 | 4048.2 |
| resnet18_structured.onnx | 91.78 | 22.71 | 0.504 | 2170.4 |
| resnet18_unstructured.onnx | 91.84 | 44.69 | 1.142 | 1136.1 |

ONNX accuracy matches PyTorch for FP32, unstructured and structured exactly; INT8 differs by 0.12 pt (91.68 vs 91.56) due to a different quantization tool. ORT is faster than eager PyTorch on CPU (1.12 vs 4.86 ms FP32) because of graph optimisation.

## 6. Conclusions and limitations
- INT8 quantization gives ~4x smaller models and 5 to 12x faster CPU inference at <= 0.15 pt accuracy cost; QAT matched FP32.
- Structured pruning to half the channels halves compute at no accuracy cost after fine-tuning; unstructured pruning mainly helps compressibility.
- Limitations: shortened training schedules (12 / 3 / 1 / 5 epochs) for time, so absolute accuracy could be a little higher with the full defaults; latency numbers are from one desktop CPU with 4 threads and are not representative of ARM edge devices; the QAT model has no ONNX export.

## 7. Reproduce
See `README.md`. Everything is run by `bash fast.sh` (shortened) or `bash run_all.sh` (full). Terminal output: `results/run_log.txt`.
