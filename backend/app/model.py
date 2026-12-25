"""Gradient-boosted tree scoring and exact TreeSHAP in plain Python.

The serving side needs no LightGBM, NumPy or native libraries, which keeps the
function small and quick to start. Tests compare both functions to LightGBM.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

ARTIFACTS = Path(__file__).parent / "artifacts"


@lru_cache
def artifact(name: str):
    return json.loads((ARTIFACTS / name).read_text())


def _leaf(node: dict, x: list[float]) -> float:
    while "v" not in node:
        node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
    return node["v"]


def vector(features: dict, name: str = "model.json") -> list[float]:
    return [float(features[f]) for f in artifact(name)["features"]]


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def score(features: dict, name: str = "model.json") -> float:
    x = vector(features, name)
    return sigmoid(sum(_leaf(tree, x) for tree in artifact(name)["trees"]))


# TreeSHAP (Lundberg et al., 2018, algorithm 2). A path element is
# [feature, fraction of zeros, fraction of ones, permutation weight].
def _extend(path, zero, one, feature):
    depth = len(path)
    path.append([feature, zero, one, 1.0 if depth == 0 else 0.0])
    for i in range(depth - 1, -1, -1):
        path[i + 1][3] += one * path[i][3] * (i + 1) / (depth + 1)
        path[i][3] = zero * path[i][3] * (depth - i) / (depth + 1)


def _unwind(path, index):
    depth = len(path) - 1
    zero, one = path[index][1], path[index][2]
    carry = path[depth][3]
    for i in range(depth - 1, -1, -1):
        if one != 0:
            previous = path[i][3]
            path[i][3] = carry * (depth + 1) / ((i + 1) * one)
            carry = previous - path[i][3] * zero * (depth - i) / (depth + 1)
        else:
            path[i][3] = path[i][3] * (depth + 1) / (zero * (depth - i))
    for i in range(index, depth):
        path[i][:3] = path[i + 1][:3]
    path.pop()


def _unwound_sum(path, index):
    copy = [element[:] for element in path]
    _unwind(copy, index)
    return sum(element[3] for element in copy)


def _walk(node, x, phi, path, zero, one, feature):
    path = [element[:] for element in path]
    _extend(path, zero, one, feature)
    if "v" in node:
        for i in range(1, len(path)):
            f, z, o, _ = path[i]
            phi[f] += _unwound_sum(path, i) * (o - z) * node["v"]
        return
    split = node["f"]
    hot, cold = (node["l"], node["r"]) if x[split] <= node["t"] else (node["r"], node["l"])
    incoming_zero = incoming_one = 1.0
    for i in range(1, len(path)):
        if path[i][0] == split:
            incoming_zero, incoming_one = path[i][1], path[i][2]
            _unwind(path, i)
            break
    _walk(hot, x, phi, path, incoming_zero * hot["n"] / node["n"], incoming_one, split)
    _walk(cold, x, phi, path, incoming_zero * cold["n"] / node["n"], 0.0, split)


def _expected(node: dict) -> float:
    if "v" in node:
        return node["v"]
    left, right = node["l"], node["r"]
    return (_expected(left) * left["n"] + _expected(right) * right["n"]) / node["n"]


def explain(features: dict, name: str = "model.json") -> tuple[float, dict[str, float]]:
    """Return (baseline, contribution per feature), both in log-odds."""
    model = artifact(name)
    x = vector(features, name)
    phi = [0.0] * len(x)
    baseline = 0.0
    for tree in model["trees"]:
        baseline += _expected(tree)
        _walk(tree, x, phi, [], 1.0, 1.0, -1)
    return baseline, dict(zip(model["features"], phi))
