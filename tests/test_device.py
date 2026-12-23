"""GPU detection helpers — same behavior as sam2-detector."""

import os

from models.common import (
    SAM3_CKPT_NAME,
    SAM3_MODEL_ID,
    GatedCheckpointError,
    apply_hf_token_from_files,
    checkpoint_search_dirs,
    find_bundled_checkpoint,
    is_gated_access_error,
    resolve_checkpoint_path,
    wrap_checkpoint_error,
)
from models.loader import video_predictor_supported


def test_tqdm_silence_allows_hf_hub_download():
    """tqdm stub must keep set_lock so Hub's lazy hf_hub_download import works."""
    import models.tqdm_silence  # noqa: F401

    # isort: split
    import tqdm
    from huggingface_hub import hf_hub_download

    assert callable(hf_hub_download)
    assert hasattr(tqdm.tqdm, "set_lock")


def test_sam3_model_builder_imports_after_tqdm_silence():
    """Regression for the sam3-segments resource build ImportError."""
    import models.tqdm_silence  # noqa: F401

    # isort: split
    from sam3.model_builder import build_sam3_image_model

    assert callable(build_sam3_image_model)
    assert video_predictor_supported("cuda", "torch") is True
    assert video_predictor_supported("cpu", "torch") is False
    assert video_predictor_supported("mps", "torch") is False


def test_model_id_is_public_sam3_not_sam2():
    assert SAM3_MODEL_ID == "facebook/sam3"
    assert SAM3_CKPT_NAME == "sam3.pt"


def test_hf_token_file_in_cwd_is_loaded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    (tmp_path / "hf_token").write_text("# comment\nhf_test_token_for_unit_test\n")
    apply_hf_token_from_files()
    assert os.environ.get("HF_TOKEN") == "hf_test_token_for_unit_test"
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)


def test_checkpoint_search_includes_repo_and_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dirs = checkpoint_search_dirs()
    assert any(str(tmp_path) == d or str(tmp_path) in d for d in dirs)
    found = find_bundled_checkpoint()
    # A developer checkout may already have checkpoints/sam3.pt; cwd must not
    # be the only place we look, and we must not invent a file under tmp_path.
    if found is None:
        return
    assert found.endswith(f"checkpoints/{SAM3_CKPT_NAME}")
    assert str(tmp_path) not in found


def test_gated_repo_error_is_explained():
    class GatedRepoError(Exception):
        pass

    err = GatedRepoError("Cannot access gated repo facebook/sam3")
    assert is_gated_access_error(err)
    wrapped = wrap_checkpoint_error(err)
    assert isinstance(wrapped, GatedCheckpointError)
    assert "HF_TOKEN" in str(wrapped)
    assert "huggingface.co/facebook/sam3" in str(wrapped)


def test_resolve_checkpoint_path_uses_local_file(tmp_path, monkeypatch):
    path = tmp_path / "sam3.pt"
    path.write_bytes(b"fake")
    monkeypatch.setattr("models.common.find_bundled_checkpoint", lambda: str(path))
    assert resolve_checkpoint_path() == str(path)


def test_resolve_checkpoint_path_does_not_download(monkeypatch):
    monkeypatch.setattr("models.common.find_bundled_checkpoint", lambda: None)
    try:
        resolve_checkpoint_path()
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError as err:
        text = str(err)
        assert "first_run" in text
        assert "HF_TOKEN" in text
        assert "2 minutes" in text


def test_loader_never_downloads_from_huggingface():
    import inspect

    from models import loader

    source = inspect.getsource(loader)
    assert "load_from_HF=False" in source
    assert "load_from_HF=checkpoint_path is None" not in source


def test_unrelated_error_is_not_rewritten():
    err = RuntimeError("CUDA out of memory")
    assert not is_gated_access_error(err)
    assert wrap_checkpoint_error(err) is err


def test_sam3_amp_context_is_a_context_manager():
    from models.common import sam3_amp_context

    with sam3_amp_context("cpu", "torch"):
        pass


VINO1_INIT_ERROR = (
    "CUDA unknown error - this may be due to an incorrectly set up environment, e.g. "
    "changing env variable CUDA_VISIBLE_DEVICES after program start. Setting the "
    "available devices to be zero."
)


def _hung_gpu(monkeypatch):
    """A CUDA build of torch on a machine whose GPU the driver cannot initialize."""
    import torch

    def init():
        raise RuntimeError(VINO1_INIT_ERROR)

    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "init", init)


def test_fallback_reason_reports_the_driver_error(monkeypatch):
    from models.common import _cpu_fallback_reason

    _hung_gpu(monkeypatch)
    reason = _cpu_fallback_reason()
    assert "failed to initialize" in reason
    assert "CUDA unknown error" in reason
    assert "dmesg" in reason


def test_fallback_reason_without_a_driver_error_is_unchanged(monkeypatch):
    import torch

    from models.common import _cpu_fallback_reason

    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    assert "no device is visible" in _cpu_fallback_reason()


def test_build_failure_on_cpu_from_the_vino1_log_is_explained(monkeypatch):
    from models.common import AcceleratorRequiredError, wrap_model_build_error

    _hung_gpu(monkeypatch)
    wrapped = wrap_model_build_error(RuntimeError(VINO1_INIT_ERROR), "cpu")
    assert isinstance(wrapped, AcceleratorRequiredError)
    text = str(wrapped)
    assert text.startswith("SAM3 needs a GPU on this machine and none is usable")
    assert "cannot fall back to cpu" in text
    assert text.count("CUDA unknown error") == 1


def test_build_failure_is_not_rewritten_when_it_is_not_about_the_gpu(monkeypatch):
    from models.common import wrap_model_build_error

    _hung_gpu(monkeypatch)
    on_gpu = RuntimeError("CUDA out of memory")
    assert wrap_model_build_error(on_gpu, "cuda") is on_gpu
    truncated = RuntimeError("PytorchStreamReader failed reading zip archive")
    assert wrap_model_build_error(truncated, "cpu") is truncated


def test_gated_checkpoint_error_wins_over_the_gpu_explanation():
    from models.common import wrap_model_build_error

    err = RuntimeError("401 Client Error: cannot access gated repo facebook/sam3")
    assert isinstance(wrap_model_build_error(err, "cpu"), GatedCheckpointError)


def test_checkpoint_found_in_module_data(tmp_path, monkeypatch):
    monkeypatch.setenv("VIAM_MODULE_DATA", str(tmp_path))
    assert str(tmp_path) in checkpoint_search_dirs()
