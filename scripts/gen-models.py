#!/usr/bin/env python3
"""Write the tests' models, tests/data/*.onnx, without needing the onnx package: an ONNX file is a protocol buffer."""
import pathlib


def number(n):
    out = b''
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def field(k, v):
    if isinstance(v, int):
        return number(k << 3) + number(v)
    v = v.encode() if isinstance(v, str) else v
    return number(k << 3 | 2) + number(len(v)) + v


def port(name, kind, dims):
    shape = b''.join(field(1, field(2, d) if isinstance(d, str) else field(1, d)) for d in dims)
    return field(1, name) + field(2, field(1, field(1, kind) + field(2, shape)))


def node(op, inputs, outputs):
    return b''.join(field(1, i) for i in inputs) + b''.join(field(2, o) for o in outputs) + field(4, op)


def model(path, nodes, inputs, outputs):
    graph = b''.join(field(1, node(*n)) for n in nodes) + field(2, 'test')
    graph += b''.join(field(11, port(*p)) for p in inputs) + b''.join(field(12, port(*p)) for p in outputs)
    path.write_bytes(field(1, 8) + field(7, graph) + field(8, field(1, '') + field(2, 13)))


FLOAT, INT64, STRING = 1, 7, 8
data = pathlib.Path(__file__).resolve().parent.parent / 'tests' / 'data'
model(data / 'add.onnx', [('Add', ['x', 'y'], ['sum']), ('Shape', ['x'], ['shape'])],
      [('x', FLOAT, ['n', 2]), ('y', FLOAT, ['n', 2])], [('sum', FLOAT, ['n', 2]), ('shape', INT64, [2])])
model(data / 'text.onnx', [('Identity', ['t'], ['same'])], [('t', STRING, ['n'])], [('same', STRING, ['n'])])
