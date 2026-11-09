"""Just enough of the ONNX file format to read a policy's graph and weights, with no onnx package (the sim venv has only onnxruntime,
and a phone hotspot shouldn't fetch one for this). A protobuf wire-format walk over the fields of onnx.proto that are needed."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DTYPES = {1: np.float32, 6: np.int32, 7: np.int64, 11: np.float64}


def _fields(buf: bytes):
    """(field number, wire type, value): varints as int, length-delimited as bytes."""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        no, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v, i = buf[i:i + 8], i + 8
        elif wt == 2:
            ln, i = _varint(buf, i)
            v, i = buf[i:i + ln], i + ln
        elif wt == 5:
            v, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"wire type {wt}")
        yield no, wt, v


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    out = shift = 0
    while True:
        b = buf[i]
        i += 1
        out |= (b & 0x7f) << shift
        shift += 7
        if not b & 0x80:
            return out, i


def _tensor(buf: bytes) -> tuple[str, np.ndarray]:
    dims, dtype, name, raw = [], 1, "", None
    floats, ints = [], []
    for no, wt, v in _fields(buf):
        if no == 1:
            if wt == 0:
                dims.append(v)
            else:
                i = 0
                while i < len(v):
                    d, i = _varint(v, i)
                    dims.append(d)
        elif no == 2:
            dtype = v
        elif no == 8:
            name = v.decode()
        elif no == 9:
            raw = v
        elif no == 4:
            floats.append(np.frombuffer(v, np.float32))
        elif no == 7:
            if wt == 0:
                ints.append(np.array([v], np.int64))
            else:
                i, got = 0, []
                while i < len(v):
                    d, i = _varint(v, i)
                    got.append(d)
                ints.append(np.array(got, np.int64))
    if raw is not None:
        a = np.frombuffer(raw, DTYPES[dtype]).copy()
    elif floats:
        a = np.concatenate(floats)
    elif ints:
        a = np.concatenate(ints)
    else:
        a = np.zeros(0, DTYPES[dtype])
    # a negative int64 comes through a varint as a huge unsigned value
    return name, a.reshape(dims) if dims else a.reshape(())


@dataclass
class Node:
    op: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict = field(default_factory=dict)


@dataclass
class Graph:
    nodes: list[Node]
    init: dict
    inputs: list[str]
    outputs: list[str]
    opset: int


def _attr(buf: bytes) -> tuple[str, object]:
    name, f, i, t, ints, s = "", None, None, None, [], None
    for no, wt, v in _fields(buf):
        if no == 1:
            name = v.decode()
        elif no == 2:
            f = float(np.frombuffer(v, np.float32)[0])
        elif no == 3:
            i = v if v < 2 ** 63 else v - 2 ** 64
        elif no == 4:
            s = v
        elif no == 5:
            t = _tensor(v)[1]
        elif no == 8:
            ints.append(v if v < 2 ** 63 else v - 2 ** 64)
    value = next((x for x in (t, f, i, s) if x is not None), ints)
    return name, value


def load(path: Path) -> Graph:
    data = Path(path).read_bytes()
    nodes, init, inputs, outputs, opset = [], {}, [], [], 0
    graph = None
    for no, wt, v in _fields(data):
        if no == 7:
            graph = v
        elif no == 8:
            for n2, _, v2 in _fields(v):
                if n2 == 2:
                    opset = v2
    for no, wt, v in _fields(graph):
        if no == 1:
            ins, outs, op, attrs = [], [], "", {}
            for n2, _, v2 in _fields(v):
                if n2 == 1:
                    ins.append(v2.decode())
                elif n2 == 2:
                    outs.append(v2.decode())
                elif n2 == 4:
                    op = v2.decode()
                elif n2 == 5:
                    k, a = _attr(v2)
                    attrs[k] = a
            nodes.append(Node(op, ins, outs, attrs))
        elif no == 5:
            k, a = _tensor(v)
            init[k] = a
        elif no == 11:
            inputs.append(next(v2.decode() for n2, _, v2 in _fields(v) if n2 == 1))
        elif no == 12:
            outputs.append(next(v2.decode() for n2, _, v2 in _fields(v) if n2 == 1))
    return Graph(nodes, init, inputs, outputs, opset)
