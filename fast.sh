#!/usr/bin/env bash
set -e
source venv/bin/activate
python train_baseline.py --epochs 12
python ptq.py
python qat.py --epochs 3
python prune_unstructured.py --target-sparsity 0.8 --iterations 5 --ft-epochs 1
python prune_structured.py --prune-ratio 0.5 --ft-epochs 5
python export_onnx.py
python benchmark_quantization.py
python benchmark_pruning.py
python onnx_inference.py
python make_report_tables.py
echo ALLDONE
