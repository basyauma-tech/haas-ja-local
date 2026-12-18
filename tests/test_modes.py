"""Haas-ja-v1.5の出力スタイル（モード）: 構成の読み書き、変換、各バックエンドの切り替え。"""

import json

import numpy as np
import pytest

from haas_ja_local.config import HaasConfig, check_mode
from haas_ja_local.nemo_checkpoint import read_nemo
from haas_ja_local.torch_model import load_torch_model

ATOL = 1e-4


def _mel(config, n_frames, seed=0):
    padded = -(-n_frames // config.pad_to) * config.pad_to
    return np.random.default_rng(seed).standard_normal((config.n_mels, padded)).astype(np.float32)


def _logits(backend, mode, token):
    """SOS直後と、その次の1ステップのlogits。"""
    backend.set_mode(mode)
    enc = backend.encode(_mel(backend.config, 32), 32)
    first, state = backend.step(enc, 0, backend.config.blank_id, backend.init_state())
    second, _ = backend.step(enc, 1, token, state)
    return np.stack([first, second])


def test_config_json_round_trip(tmp_path, modes_config):
    modes_config.to_json(tmp_path / "config.json")
    data = json.loads((tmp_path / "config.json").read_text())
    assert (data["default_mode"], data["mode_tags"]) == ("verbatim", ["intended"])
    assert HaasConfig.from_json(tmp_path / "config.json") == modes_config
    assert modes_config.modes == ("verbatim", "intended")


def test_v1_0_config_has_no_modes(tmp_path):
    HaasConfig().to_json(tmp_path / "config.json")
    assert "mode_tags" not in json.loads((tmp_path / "config.json").read_text())
    assert HaasConfig().modes == ()
    with pytest.raises(ValueError, match="no modes"):
        check_mode(HaasConfig(), "intended")


def test_read_nemo_reads_modes_and_drops_speaker_weights(modes_nemo, modes_config):
    ckpt = read_nemo(modes_nemo)
    assert ckpt.config.mode_tags == ("intended",)
    assert ckpt.config.source_repo == "third-intelligence/Haas-ja-v1.5"
    assert tuple(ckpt.state_dict["mode_tags.prednet_term"].shape) == (1, modes_config.pred_hidden)
    assert not [k for k in ckpt.state_dict if k.startswith("speaker_")]


def test_torch_mode_adds_the_vector_to_the_embedding(modes_nemo):
    model, _ = load_torch_model(modes_nemo)
    verbatim = _logits(model, "verbatim", 3)
    intended = _logits(model, "intended", 3)
    assert not np.allclose(verbatim, intended, atol=ATOL)
    # 既定へ戻すと元の出力になる
    np.testing.assert_array_equal(_logits(model, "verbatim", 3), verbatim)
    with pytest.raises(ValueError, match="unknown mode"):
        model.set_mode("summary")

    # emb(y) + mと同じ: 埋め込み表にmを足したモデルの既定モードと一致する
    import torch

    folded, _ = load_torch_model(modes_nemo)
    with torch.no_grad():
        folded.decoder.prediction.embed.weight += folded.mode_tags.prednet_term[0]
    np.testing.assert_allclose(_logits(folded, "verbatim", 3), intended, atol=ATOL)


def test_mlx_modes_match_torch(modes_nemo, tmp_path):
    mx = pytest.importorskip("mlx.core")
    from haas_ja_local.convert.mlx import convert_nemo_to_mlx
    from haas_ja_local.mlx_model import HaasMLX

    convert_nemo_to_mlx(modes_nemo, tmp_path)
    torch_model, _ = load_torch_model(modes_nemo)
    model = HaasMLX.load(tmp_path, compute_dtype=mx.float32)
    for mode in ("verbatim", "intended", "verbatim"):
        np.testing.assert_allclose(_logits(model, mode, 3), _logits(torch_model, mode, 3), atol=ATOL, rtol=ATOL)


def test_onnx_modes_match_torch(modes_nemo, tmp_path):
    pytest.importorskip("onnxruntime")
    from haas_ja_local.convert.onnx import export_onnx, quantize_int8
    from haas_ja_local.onnx_model import HaasONNX

    export_onnx(modes_nemo, tmp_path)
    assert (tmp_path / "fp32" / "decoder_joint_intended.onnx").is_file()
    assert "decoder_joint_intended.onnx" in (tmp_path / "fp32" / "SHA256SUMS").read_text()
    torch_model, _ = load_torch_model(modes_nemo)
    model = HaasONNX.load(tmp_path)
    for mode in ("verbatim", "intended", "verbatim"):
        np.testing.assert_allclose(_logits(model, mode, 3), _logits(torch_model, mode, 3), atol=1e-3, rtol=1e-3)

    quantize_int8(tmp_path / "fp32", tmp_path / "int8")
    assert (tmp_path / "int8" / "decoder_joint_intended.onnx").is_file()
    HaasONNX.load(tmp_path, variant="int8").set_mode("intended")


def test_transcribe_rejects_a_mode_on_a_model_without_modes(tiny_nemo):
    from haas_ja_local.pipeline import load_model, transcribe

    backend, tokenizer = load_model(tiny_nemo)
    with pytest.raises(ValueError, match="no modes"):
        transcribe(backend, tokenizer, np.zeros(16000, dtype=np.float32), mode="intended")
