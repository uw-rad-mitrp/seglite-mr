#!/usr/bin/env python3
"""Cut model/trunk.onnx into the pieces the page's low-memory mode runs.

    python3 split_trunk.py            # model/
    python3 split_trunk.py DIR

trunk.onnx sees the whole 3 mm volume at once; its first layer alone (16 channels at full
resolution, before and after normalisation) decides how much memory the runtime needs. The
low-memory mode runs the two full-resolution convolutions slab by slab instead and lets the
runtime normalise one channel at a time. The pieces hold exactly the nodes and weights of
trunk.onnx, so no weights file is needed to make them:

    stem.onnx   x (1,1,d,Y,Z)       -> c (1,16,d,Y,Z)        the stem's 3x3x3 convolution only
    norm1.onnx  v (1,1,X,Y,Z), scale (1), bias (1) -> y      instance normalisation of one channel
    down.onnx   s (1,16,d,Y,Z)      -> r (1,32,d/2,Y/2,Z/2)  the stride-2 convolution after the stem
    rest.onnx   r (1,32,X2,Y2,Z2)   -> l1                    everything after that convolution

Their sizes and SHA-256 digests are added to meta.json. scripts/export_onnx.py runs this after
writing trunk.onnx. Needs the `onnx` package.
"""
import hashlib
import json
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def rename(model, old, new):
    for node in model.graph.node:
        for names in (node.input, node.output):
            for i, n in enumerate(names):
                if n == old:
                    names[i] = new
    for v in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if v.name == old:
            v.name = new


def split(out: Path) -> dict:
    trunk = out / "trunk.onnx"
    full = onnx.load(str(trunk))
    nodes = list(full.graph.node)
    stem_conv, stem_norm, stem_act, down_conv = nodes[0], nodes[1], nodes[2], nodes[3]
    kinds = [n.op_type for n in nodes[:4]]
    if kinds != ["Conv", "InstanceNormalization", "LeakyRelu", "Conv"] or stem_act.output[0] != "s0":
        raise SystemExit(f"{trunk}: the first nodes are {kinds}, not the stem and the first downsampling convolution")
    c, s0, r = stem_conv.output[0], stem_act.output[0], down_conv.output[0]
    eps = next(a.f for a in stem_norm.attribute if a.name == "epsilon")
    jobs = [("stem", ["x"], [c], {c: "c"}), ("down", [s0], [r], {s0: "s", r: "r"}), ("rest", [r], ["l1"], {r: "r"})]
    for name, inputs, outputs, names in jobs:
        path = out / f"{name}.onnx"
        onnx.utils.extract_model(str(trunk), str(path), inputs, outputs)
        m = onnx.load(str(path))
        for old, new in names.items():
            rename(m, old, new)
        onnx.checker.check_model(m)
        onnx.save(m, str(path))
    dims = [1, 1, "x", "y", "z"]
    norm = helper.make_model(
        helper.make_graph(
            [helper.make_node("InstanceNormalization", ["v", "scale", "bias"], ["y"], epsilon=eps)], "norm1",
            [helper.make_tensor_value_info("v", TensorProto.FLOAT, dims),
             helper.make_tensor_value_info("scale", TensorProto.FLOAT, [1]),
             helper.make_tensor_value_info("bias", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, dims)]),
        opset_imports=list(full.opset_import), ir_version=full.ir_version)
    onnx.checker.check_model(norm)
    onnx.save(norm, str(out / "norm1.onnx"))

    digests = {}
    for name in ("stem", "norm1", "down", "rest"):
        path = out / f"{name}.onnx"
        digests[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        print(f"{path}: {path.stat().st_size / 2**20:.2f} MiB")
    meta_path = out / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["files"].update(digests)
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"Updated {meta_path}")
    return digests


if __name__ == "__main__":
    split(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "model")
