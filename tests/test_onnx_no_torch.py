"""Guard: with backend "onnx" our code path never imports torch or sam3.

Runs in the normal dev venv (torch may be installed); a meta_path finder makes
any torch/sam3/osam import fail loudly. Proves the ONNX path is torch-free,
not that the whole dependency tree is.
"""

import os
import subprocess
import sys
import textwrap

SRC = os.path.join(os.path.dirname(__file__), "..", "src")

SCRIPT = textwrap.dedent(
    """
    import sys, threading, types
    from types import SimpleNamespace as NS

    class Block:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in ("torch", "torchvision", "sam3", "osam"):
                raise ImportError(f"blocked import on ONNX path: {name}")
            return None

    sys.meta_path.insert(0, Block())
    ort = types.ModuleType("onnxruntime")
    ort.__version__ = "0.0-test"
    ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    sys.modules["onnxruntime"] = ort

    import numpy as np
    from models import common, loader
    from models.backend import BackendChoice
    from models.sam3 import Sam3  # noqa: F401
    from models.sam3_segments import Sam3Segments
    from models.onnx_processor import OsamProcessor

    assert common.select_device("onnx") == "cpu"
    assert common.runtime_info("onnx")["backend"] == "onnx"
    assert loader.video_predictor_supported("cuda", "onnx") is False

    class FakeClient:
        def segment(self, model, image, **kw):
            mask = np.ones((4, 4), dtype=bool)
            return [NS(bounding_box=NS(xmin=2, ymin=3, xmax=5, ymax=6), score=0.9, mask=mask)]

    seg = Sam3Segments.__new__(Sam3Segments)
    seg._lock = threading.Lock()
    seg._device = "cpu"
    seg._choice = BackendChoice("onnx", "default")
    seg._label = "cup"
    seg._confidence_threshold = 0.5
    seg._processor = OsamProcessor(FakeClient(), 0.5)
    dets, masks = seg._sam3_text_prompt(np.zeros((10, 12, 3), dtype=np.uint8))
    assert len(dets) == 1 and len(masks) == 1
    assert masks[0].shape == (10, 12) and masks[0].sum() == 16

    assert "torch" not in sys.modules
    print("OK")
    """
)


def test_onnx_path_never_imports_torch():
    env = dict(os.environ, PYTHONPATH=os.path.abspath(SRC))
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().endswith("OK")
