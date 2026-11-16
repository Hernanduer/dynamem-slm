#!/bin/sh
# Runs v16, then carries v14-s0 on from its last checkpoint (one run at a time on the shared card).
cd /home/lucas/agents/slm || exit 1
sh runs/v16.sh
step=$(.venv/bin/python -c "import torch; print(torch.load('runs/v14-s0/optim.pt', map_location='cpu')['step'])")
echo "v16 done at $(date +%H:%M:%S); v14-s0 goes on from step $step"
exec sh runs/v14-s0.sh "$step" runs/v14-s0/model.pt
