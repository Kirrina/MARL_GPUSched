"""MARL GPU Scheduling V1 (package `gpusched`).

Hai phia kien truc (kiem bang tests/test_import_boundaries.py), KHONG gan co dinh cho nguoi:
  contracts/                      : hop dong chung C0-C3, chi thu vien chuan
  sim/ baselines/ calibration/    : phia ENVIRONMENT (khong import learning/workload/eval)
  learning/ workload/ eval/       : phia LEARNING   (khong import sim/baselines/calibration)
  experiments/                    : ghep hai phia (Cum 4 tro di)
Viec duoc chia theo CUM tuan tu: xem docs/CLUSTERS.md. Xem tien do: python -m gpusched status
"""
