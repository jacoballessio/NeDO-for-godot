"""Flatten a NeDO checkpoint into the layout the Godot shaders index (W_* offsets in nedo_kernels.glsl).

Usage: python3 tools/export_weights.py path/to/checkpoint.pt addons/nedo/weights/name.tres "description"
"""
import sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from load_pt import load

ORDER = [  # (state-dict key, transpose?)
    ("input_encoder.0.weight", False), ("input_encoder.0.bias", False),
    ("input_encoder.2.weight", False), ("input_encoder.2.bias", False),
    ("blocks.0.norm1.weight", False), ("blocks.0.norm1.bias", False),
    ("blocks.0.projection.weight", False), ("blocks.0.projection.bias", False),
    ("blocks.0.norm2.weight", False), ("blocks.0.norm2.bias", False),
    ("blocks.0.mlp.0.weight", False), ("blocks.0.mlp.0.bias", False),
    ("blocks.0.mlp.2.weight", True), ("blocks.0.mlp.2.bias", False),
    ("output_norm.weight", False), ("output_norm.bias", False),
    ("direction_head.0.weight", False), ("direction_head.0.bias", False),
    ("direction_head.2.weight", False), ("direction_head.2.bias", False),
    ("scale_head.0.weight", False), ("scale_head.0.bias", False),
    ("scale_head.2.weight", False), ("scale_head.2.bias", False),
]

def flatten(path):
    ck = load(path)
    cfg = ck["config"]["network"]
    assert cfg["width"] == 96 and cfg["depth"] == 1, cfg
    net = ck["network"]
    assert set(net) == {k for k, _ in ORDER}, set(net) ^ {k for k, _ in ORDER}
    parts, offsets, at = [], {}, 0
    for key, transpose in ORDER:
        a = net[key].astype(np.float32)
        a = np.ascontiguousarray(a.T if transpose else a).ravel()
        offsets[key] = at
        at += a.size
        parts.append(a)
    return np.concatenate(parts), offsets, cfg

if __name__ == "__main__":
    src, dst, name = sys.argv[1], sys.argv[2], sys.argv[3]
    flat, offsets, cfg = flatten(src)
    for k, v in offsets.items():
        print(f"{v:7d} {k}")
    print("total", flat.size)
    body = ", ".join(format(float(x), ".9g") for x in flat)
    with open(dst, "w") as fh:
        fh.write('[gd_resource type="Resource" script_class="NeDOWeights" load_steps=2 format=3]\n\n')
        fh.write('[ext_resource type="Script" path="res://addons/nedo/nedo_weights.gd" id="1_w"]\n\n')
        fh.write('[resource]\nscript = ExtResource("1_w")\n')
        fh.write(f'checkpoint = "{name}"\n')
        fh.write(f'initial_scale = {cfg["initial_scale"]!r}\n')
        fh.write(f"data = PackedFloat32Array({body})\n")
