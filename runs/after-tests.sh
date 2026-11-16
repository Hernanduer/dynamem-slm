#!/bin/sh
# Starts v14-s0 again once the short tests (exp-look, then exp-who6) have left the GPU: the card is shared
# with another session's jobs, and the main run plus a test filled its memory (15.6 of 16.4 GB at 02:21).
cd /home/lucas/agents/slm || exit 1
while pgrep -f '[e]xp-look|[e]xp-who6' > /dev/null; do sleep 10; done
step=$(.venv/bin/python -c "import torch; print(torch.load('runs/v14-s0/optim.pt', map_location='cpu')['step'])")
echo "tests done at $(date +%H:%M:%S); v14-s0 goes on from step $step"
exec sh runs/v14-s0.sh "$step" runs/v14-s0/model.pt
