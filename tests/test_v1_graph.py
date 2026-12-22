import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402

from meiteilon2.baselines.v1_graph import ADD, add_plan_input  # noqa: E402


def test_correction_is_added_before_the_curve_is_drawn():
    f = TensorProto.FLOAT
    g = helper.make_graph(
        [helper.make_node("Mul", ["noise", "noise"], ["contours"]), helper.make_node("Neg", ["contours"], ["lf0"])], "g",
        [helper.make_tensor_value_info("noise", f, [1, "S", 4])],
        [helper.make_tensor_value_info(n, f, [1, "S", 4]) for n in ("contours", "lf0")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    add_plan_input(m.graph)
    onnx.checker.check_model(m)
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    x, d = np.full((1, 3, 4), 2, np.float32), np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    contours, lf0 = s.run(["contours", "lf0"], {"noise": x, ADD: d})
    assert np.allclose(contours, 4 + d) and np.allclose(lf0, -(4 + d))
    with pytest.raises(ValueError):
        add_plan_input(m.graph)
