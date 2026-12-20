"""Generate DirectML graphs for Google's pinned GMR and GLR v4 signatures.

Only the image-only graph of this exact model is supported. Large constants
reference their original byte ranges inside the TFLite files.
"""

import hashlib
import json
import mmap
import sys
from pathlib import Path

import numpy as np
import onnx
import tflite as tf
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

ROOT = Path(__file__).resolve().parents[1] / "src/bridge"


def options(op, cls):
    tab = op.BuiltinOptions()
    obj = cls()
    obj.Init(tab.Bytes, tab.Pos)
    return obj


def export(path):
    spec = json.loads((ROOT / "models.json").read_text())[path.stem]
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("Wrong model version")
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    model = tf.Model.GetRootAsModel(data, 0)
    graph = model.Subgraphs(0)
    codes = {i: k for k, i in vars(tf.BuiltinOperator).items() if isinstance(i, int)}
    weights = {}
    nodes = []

    def shape(i):
        return graph.Tensors(int(i)).ShapeAsNumpy().tolist()

    def tensor(i):
        name = f"t{i}"
        b = model.Buffers(graph.Tensors(int(i)).Buffer())
        size = b.Size() or b.DataLength()
        if size and name not in weights:
            offset = b.Offset() or b._tab.Vector(b._tab.Offset(4))
            if size < 4096:
                weights[name] = nh.from_array(
                    np.frombuffer(data, dtype="<f4", count=size // 4, offset=offset).reshape(
                        shape(i)
                    ),
                    name,
                )
            else:
                value = T(name=name, data_type=T.FLOAT, dims=shape(i), data_location=T.EXTERNAL)
                for key, val in dict(location=path.name, offset=offset, length=size).items():
                    value.external_data.add(key=key, value=str(val))
                weights[name] = value
        return name

    def ints(i):
        b = model.Buffers(graph.Tensors(int(i)).Buffer())
        offset = b.Offset() or b._tab.Vector(b._tab.Offset(4))
        return np.frombuffer(
            data, dtype="<i4", count=(b.Size() or b.DataLength()) // 4, offset=offset
        ).tolist()

    def constant(seq):
        key = "c" + str(len(weights))
        weights[key] = nh.from_array(np.asarray(seq, np.int64), key)
        return key

    def scalar(value):
        key = "f" + str(value)
        weights[key] = nh.from_array(np.asarray(value, np.float32), key)
        return key

    def emit(kind, args, out=None, **kw):
        key = out or f"n{len(nodes)}"
        nodes.append(h.make_node(kind, args, [key], **kw))
        return key

    simple = {
        "ADD": "Add",
        "MUL": "Mul",
        "MAXIMUM": "Max",
        "ABS": "Abs",
        "DIV": "Div",
        "NEG": "Neg",
        "LOG": "Log",
        "EXP": "Exp",
        "RELU": "Relu",
        "SOFTMAX": "Softmax",
    }
    simple.update(MINIMUM="Min", SIGN="Sign", LESS_EQUAL="LessOrEqual", SELECT="Where")
    for index in range(graph.OperatorsLength()):
        op = graph.Operators(index)
        code = codes[model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()]
        ids = op.InputsAsNumpy().tolist()
        targets = op.OutputsAsNumpy().tolist()
        out = f"t{targets[0]}"
        x = tensor(ids[1] if code == "SPLIT" else ids[0])
        if code in simple:
            emit(simple[code], list(map(tensor, ids)), out)
        elif code == "SUB":
            fused = options(op, tf.SubOptions).FusedActivationFunction()
            y = emit("Sub", [x, tensor(ids[1])], None if fused else out)
            if fused:
                emit("Relu", [y], out)
        elif code == "CAST":
            emit("Cast", [x], out, to=T.FLOAT)
        elif code in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            depth = code == "DEPTHWISE_CONV_2D"
            opt = options(op, tf.DepthwiseConv2DOptions if depth else tf.Conv2DOptions)
            a = emit("Transpose", [x], perm=[0, 3, 1, 2])
            w = emit("Transpose", [tensor(ids[1])], perm=[3, 0, 1, 2] if depth else [0, 3, 1, 2])
            z = emit(
                "Conv",
                [a, w, tensor(ids[2])],
                strides=[opt.StrideH(), opt.StrideW()],
                group=shape(ids[0])[-1] if depth else 1,
                auto_pad="VALID" if opt.Padding() else "SAME_UPPER",
            )
            if opt.FusedActivationFunction():
                z = emit("Relu", [z])
            emit("Transpose", [z], out, perm=[0, 2, 3, 1])
        elif code == "RESHAPE":
            emit("Reshape", [x, constant(shape(targets[0]))], out)
        elif code == "MEAN":
            emit(
                "ReduceMean",
                [x, constant(ints(ids[1]))],
                out,
                keepdims=int(len(shape(ids[0])) == len(shape(targets[0]))),
            )
        elif code == "RSQRT":
            emit("Reciprocal", [emit("Sqrt", [x])], out)
        elif code == "SQUARE":
            emit("Mul", [x, x], out)
        elif code == "TRANSPOSE":
            emit("Transpose", [x], out, perm=ints(ids[1]))
        elif code == "BATCH_MATMUL":
            w = tensor(ids[1])
            if options(op, tf.BatchMatMulOptions).AdjX():
                perm = list(range(len(shape(ids[0]))))
                perm[-2:] = perm[-2:][::-1]
                x = emit("Transpose", [x], perm=perm)
            if options(op, tf.BatchMatMulOptions).AdjY():
                perm = list(range(len(shape(ids[1]))))
                perm[-2:] = perm[-2:][::-1]
                w = emit("Transpose", [w], perm=perm)
            emit("MatMul", [x, w], out)
        elif code == "FULLY_CONNECTED":
            w = emit("Transpose", [tensor(ids[1])], perm=[1, 0])
            if not options(op, tf.FullyConnectedOptions).KeepNumDims():
                x = emit("Reshape", [x, constant([-1, shape(ids[1])[1]])])
            if len(ids) > 2 and ids[2] >= 0:
                emit("Add", [emit("MatMul", [x, w]), tensor(ids[2])], out)
            else:
                emit("MatMul", [x, w], out)
        elif code == "GELU":
            # DirectML falls back to CPU for Gelu, copying each layer twice.
            # Use LiteRT's tanh approximation in terms of native GPU ops.
            square = emit("Mul", [x, x])
            inner = emit("Add", [scalar(1), emit("Mul", [square, scalar(0.044715)])])
            scaled = emit("Mul", [emit("Mul", [x, scalar(np.sqrt(2 / np.pi))]), inner])
            factor = emit("Add", [scalar(1), emit("Tanh", [scaled])])
            emit("Mul", [emit("Mul", [x, scalar(0.5)]), factor], out)
        elif code == "SPLIT":
            nodes.append(
                h.make_node(
                    "Split",
                    [x],
                    [f"t{i}" for i in targets],
                    axis=ints(ids[0])[0],
                    num_outputs=len(targets),
                )
            )
        elif code == "PACK":
            emit(
                "Concat",
                [emit("Unsqueeze", [tensor(i), constant([-1])]) for i in ids],
                out,
                axis=-1,
            )
        elif code == "CONCATENATION":
            emit(
                "Concat",
                list(map(tensor, ids)),
                out,
                axis=options(op, tf.ConcatenationOptions).Axis(),
            )
        elif code == "SLICE":
            starts = ints(ids[1])
            ends = np.add(starts, ints(ids[2]))
            emit("Slice", [x, constant(starts), constant(ends)], out)
        else:
            raise ValueError(code)
    outputs = [
        h.make_tensor_value_info(f"t{i}", T.FLOAT, shape(i))
        for i in graph.OutputsAsNumpy()
        if path.stem == "glr" or shape(i) in ([1, 383], [1, 4, 3, 3])
    ]
    inputs = [h.make_tensor_value_info("t0", T.UINT8, shape(0))]
    result = h.make_model(
        h.make_graph(nodes, path.stem + " v4", inputs, outputs, list(weights.values())),
        opset_imports=[h.make_opsetid("", 20)],
        ir_version=10,
    )
    onnx.save(result, str(path.with_suffix(".onnx")))
    print(len(nodes), len(weights), [o.name for o in outputs])


if __name__ == "__main__":
    export(Path(sys.argv[1]))
