#!/bin/bash
# Additional measurements approved 2026-12-16; full physical CPU node / 1–2 GPUs.
SIZES=(128 256 512)
LENGTHS=(1 pi)
REPEATS=5
T=0.02
K=40
EVERY=2
STRIDE=4
HYBRID_PROCS=5
HYBRID_THREADS=4
BLOCK=256
# Keep actual fields of repeat 1; all repetitions perform the same writes.
KEEP_FIELDS=first
# Final optional MPI+CUDA tuning, after the main 90 experiments complete.
TUNING_N=512
TUNING_L=1
TUNING_BLOCKS=(128 256 512)
