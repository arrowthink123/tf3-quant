#!/usr/bin/env bash
cd /d/tf3/integrated
PY=../.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
for v in v1_soft v2_circuit v3_extend v4_h40 v5_change v7_ens; do
  echo "=== $v ==="
  $PY variants.py --variant $v
done
echo "=== v8 early: now ==="
$PY variants.py --variant now --only SR CF TA MA
echo "=== v8 early: fc ==="
$PY variants.py --variant fc --only SR CF TA MA
echo "=== v6 calibration (8 products) ==="
for s in 0.05 0.10; do
  $PY variants.py --variant v6_calib --shift $s --only MO IO AU AG CU SR MA SA
done
echo "=== DONE ==="
