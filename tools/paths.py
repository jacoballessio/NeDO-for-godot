"""Locations used by the test bench. Point NEDO_CHECKPOINT at a checkout of zhojyu/nedo's checkpoint."""
import os

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
KERNELS = os.path.join(TOOLS, "nedo_kernels.glsl")
CHECKPOINT = os.environ.get("NEDO_CHECKPOINT", os.path.join(ROOT, "..", "nedo", "checkpoints", "2026-12-05.pt"))


def network_weights():
    """State dict of the checkpoint (for ref_solver)."""
    from load_pt import load
    return load(CHECKPOINT)["network"]


def flat_weights():
    """Weights flattened in the shader layout (for cpu/host.py)."""
    from export_weights import flatten
    return flatten(CHECKPOINT)[0]
