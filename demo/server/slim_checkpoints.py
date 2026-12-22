"""Copy the demo checkpoints without training state, to upload only what inference needs.

Run from the repository root. Only for the team's own checkpoints: loading unpickles the file.
"""

from pathlib import Path

import torch

SOURCE = Path("artifacts/demo_checkpoints")
TARGET = Path("artifacts/deploy_checkpoints")
TRAINING_ONLY = ("optimizer_state_dict", "scheduler_state_dict", "early_stopping_state", "rng_state")

for path in sorted(SOURCE.glob("*/best.pt")):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload.update(dict.fromkeys(TRAINING_ONLY, {}))
    out = TARGET / path.parent.name / "best.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    print(f"{path.parent.name}: {path.stat().st_size >> 20} MB -> {out.stat().st_size >> 20} MB")
