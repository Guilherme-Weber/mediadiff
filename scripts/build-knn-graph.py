"""Builds ONNX graphs for exact top-k search on the GPU (Stage 0, spike c).

Each graph holds one chunk of the base vectors as an f16 initializer, transposed
([dim, chunk]), so the base stays on the GPU between runs and only the query block moves:

    Q [batch, dim] f32 -> Cast f16 -> MatMul(Q, D^T) -> Cast f32 -> TopK(k, axis 1)
    outputs: scores [batch, k] f32, indices [batch, k] int64 (local to the chunk)

Usage (in a Python venv with onnx + numpy):
    python scripts/build-knn-graph.py <vectors.f32> <dim> <chunk> <k> <out-dir>
"""

import pathlib
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main() -> None:
    vectors = pathlib.Path(sys.argv[1])
    dim, chunk, k = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    out_dir = pathlib.Path(sys.argv[5])
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.fromfile(vectors, dtype="<f4").reshape(-1, dim)
    for c, start in enumerate(range(0, len(data), chunk)):
        block = data[start : start + chunk]
        dt = numpy_helper.from_array(block.T.astype(np.float16).copy(), name="base_t")
        kk = numpy_helper.from_array(np.array([k], dtype=np.int64), name="k")
        nodes = [
            helper.make_node("Cast", ["query"], ["q16"], to=TensorProto.FLOAT16),
            helper.make_node("MatMul", ["q16", "base_t"], ["s16"]),
            helper.make_node("Cast", ["s16"], ["s32"], to=TensorProto.FLOAT),
            helper.make_node("TopK", ["s32", "k"], ["scores", "indices"], axis=1),
        ]
        graph = helper.make_graph(
            nodes,
            f"knn_chunk_{c}",
            [helper.make_tensor_value_info("query", TensorProto.FLOAT, ["batch", dim])],
            [
                helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", k]),
                helper.make_tensor_value_info("indices", TensorProto.INT64, ["batch", k]),
            ],
            initializer=[dt, kk],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        path = out_dir / f"knn_chunk_{c}.onnx"
        onnx.save(model, str(path))
        print(path, start, len(block))


if __name__ == "__main__":
    main()
