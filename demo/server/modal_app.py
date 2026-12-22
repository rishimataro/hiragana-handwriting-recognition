"""Run the demo server on Modal, so the app works without a laptop.

    modal volume create hirara-checkpoints
    modal volume put hirara-checkpoints artifacts/deploy_checkpoints/<key>/best.pt /<key>/best.pt
    modal deploy demo/server/modal_app.py

Checkpoints come from `slim_checkpoints.py`. Run the commands from the repository root.
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root/app")

image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install(
        "torch==2.16.0",
        "torchvision==0.29.2",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .uv_pip_install("fastapi", "python-multipart", "pillow", "pyyaml", "numpy")
    .env({"CHECKPOINT_DIR": "/checkpoints", "PYTHONPATH": "/root/app"})
    .workdir("/root/app")
    .add_local_dir(ROOT / "src", "/root/app/src", ignore=["**/__pycache__"])
    .add_local_file(ROOT / "demo/server/app.py", "/root/app/demo/server/app.py")
    .add_local_file(
        ROOT / "data/manifests/label_mapping.json",
        "/root/app/data/manifests/label_mapping.json",
    )
)

app = modal.App("hirara")
checkpoints = modal.Volume.from_name("hirara-checkpoints", create_if_missing=True)


# One small container that sleeps when idle keeps the bill inside the free credits.
@app.function(
    image=image,
    volumes={"/checkpoints": checkpoints},
    cpu=2.0,
    memory=4096,
    max_containers=1,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web():
    from demo.server.app import app as server

    return server
