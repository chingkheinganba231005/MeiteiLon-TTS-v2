"""A v1 model folder whose pitch plan can be corrected.

v1's `prosody.onnx` plans four pitch points per syllable (`contours`) and then draws the sentence's pitch
curve through them. This adds an input `contours_add` [1, S, 4], in the plan's own units, which is added to
the plan before the curve is drawn. With zeros the model is exactly v1.

  python -m meiteilon2.baselines.v1_graph OUT_DIR [--source MODEL_FOLDER_OR_HF_REPO]

The other files are linked, not copied. `V1TTS(OUT_DIR)` then takes a correction in `melody_source`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ADD = "contours_add"


def add_plan_input(graph) -> None:
    """In place, on an onnx GraphProto: contours := planned contours + contours_add."""
    from onnx import TensorProto, helper
    maker = next((i, n) for i, n in enumerate(graph.node) if "contours" in n.output)
    if any(i.name == ADD for i in graph.input):
        raise ValueError("this model already has the input")
    at, node = maker
    node.output[list(node.output).index("contours")] = "contours_planned"
    graph.node.insert(at + 1, helper.make_node("Add", ["contours_planned", ADD], ["contours"], name="add_correction"))
    graph.input.append(helper.make_tensor_value_info(ADD, TensorProto.FLOAT, [1, "S", 4]))


def make(source: Path, out: Path) -> None:
    import onnx
    out.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(source / "prosody.onnx"))
    add_plan_input(m.graph)
    onnx.checker.check_model(m)
    onnx.save(m, str(out / "prosody.onnx"))
    for f in ("text.onnx", "flow.onnx", "vocoder.onnx", "meta.json"):
        link = out / f
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to((source / f).resolve())


def main() -> None:
    from .v1_onnx import REPO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", default=REPO)
    a = ap.parse_args()
    folder = Path(a.source)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(a.source, allow_patterns=["*.onnx", "meta.json"]))
    make(folder, a.out)
    print(f"{a.out}: v1 with a correctable pitch plan")


if __name__ == "__main__":
    main()
