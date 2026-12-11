#!/bin/bash
# Same visual settings as accepted CPU visualizations. One run per case (D27).
N=128
STRIDE=4
PERIODS=1
FRAMES=200
EVERY=2
K=$((FRAMES*EVERY))
GPU_COUNTS=(1 2)
LENGTHS=(1 pi)
BLOCK_THREADS=256
