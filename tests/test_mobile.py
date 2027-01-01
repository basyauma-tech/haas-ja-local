import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from haas_ja_local import mobile  # noqa: E402
from haas_ja_local.config import HaasConfig  # noqa: E402
from haas_ja_local.convert.mlx import convert_nemo_to_mlx  # noqa: E402
from haas_ja_local.decode import greedy_tdt  # noqa: E402
from haas_ja_local.mlx_model import HaasMLX  # noqa: E402
from haas_ja_local.mobile_beam import beam_tdt  # noqa: E402


@pytest.fixture(scope="module")
def codec_path(tmp_path_factory):
    output = tmp_path_factory.mktemp("codec") / "codec.dylib"
    source = Path(mobile.__file__).with_name("mobile_codec.cpp")
    subprocess.run(["clang++", "-std=c++17", "-O2", "-shared", str(source), "-o", str(output)], check=True)
    return output


@pytest.fixture
def native(monkeypatch, codec_path):
    monkeypatch.setenv("HAAS_CODEC", str(codec_path))
    mobile.codec.cache_clear()
    yield mobile.codec()
    mobile.codec.cache_clear()


@pytest.mark.parametrize("groups", [1, 8])
def test_native_matrix(native, groups):
    q = np.random.default_rng(42).integers(-127, 128, size=(129, 128), dtype=np.int8)
    col = np.tile(np.array([2, 1, 1.25, 1], np.float16), 32)
    if groups == 8:
        data, freq, lengths = map(np.asarray, mobile.pack_matrix(q, col))
    else:
        data, freq = map(np.asarray, mobile.pack(q))
        lengths = None
    out = np.empty_like(q)
    ptr = ctypes.c_void_p
    args = (
        ptr(freq.ctypes.data),
        ptr(lengths.ctypes.data) if lengths is not None else None,
        ptr(col.ctypes.data),
        groups,
        *q.shape,
        ptr(out.ctypes.data),
    )
    assert native.haas_unpack_matrix(ptr(data.ctypes.data), data.size, *args) == 0
    np.testing.assert_array_equal(out, q)
    assert native.haas_unpack_matrix(ptr(data.ctypes.data), data.size - 1, *args) != 0


def test_stream_validation(native):
    for q in [np.zeros((16, 16), np.int8), np.arange(-128, 128, dtype=np.int8)]:
        data, freq = mobile.pack(q)
        np.testing.assert_array_equal(np.asarray(mobile.unpack(data, freq, q.shape)), q)
        with pytest.raises(ValueError):
            mobile.unpack(data[:-1], freq, q.shape)
        with pytest.raises(ValueError):
            mobile.unpack(data, mx.zeros_like(freq), q.shape)


@pytest.mark.parametrize("lo,hi", [(-1, 1), (-8, 2), (-128, 127), (0, 0), (0, 7)])
def test_trimmed_tables_native_and_python(native, lo, hi):
    rng = np.random.default_rng(212)
    codes = rng.integers(lo, hi + 1, size=(32, 128), dtype=np.int8)
    col = np.ones(128, dtype=np.float16)
    data, full, lengths = mobile.pack_matrix(codes, col)
    trimmed = np.asarray(mobile.trim_frequencies(full))
    out = np.empty((8, 256), dtype=np.uint16)
    ptr = ctypes.c_void_p
    assert native.haas_expand_freq(ptr(trimmed.ctypes.data), 8, trimmed.shape[1], ptr(out.ctypes.data)) == 0
    np.testing.assert_array_equal(out, np.asarray(full))
    np.testing.assert_array_equal(out, mobile.expand_frequencies(trimmed))
    weights = {
        "w.col": mx.array(col),
        "w.row": mx.ones(32, dtype=mx.float16),
        "w.lengths": lengths,
        "w.codes": data,
        "w.freq": mx.array(trimmed),
    }
    np.testing.assert_array_equal(np.asarray(mobile.decode_matrix(weights, "w")), codes)
    with pytest.raises(ValueError):
        mobile.expand_frequencies(trimmed[:, 1:])


def test_mobile_config(tmp_path):
    for version in ("haas-rans-v1", "haas-rans-v2"):
        cfg = HaasConfig(mobile_format=version, beam_width=6, frame_ensemble=True)
        cfg.to_json(tmp_path / "config.json")
        assert HaasConfig.from_json(tmp_path / "config.json") == cfg


def test_indexed_stream_and_invalid_groups(native, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "mobile"))
    from repack import indexed_stream

    rng = np.random.default_rng(52)
    codes = rng.integers(-3, 4, size=(64, 128), dtype=np.int8)
    streams = indexed_stream(codes)
    weights = {"matrix" + suffix: v for suffix, v in streams.items()}
    weights["matrix.row"] = mx.ones(64, dtype=mx.float16)
    weights["matrix.col"] = mx.ones(128, dtype=mx.float16)
    np.testing.assert_array_equal(np.asarray(mobile.decode_matrix(weights, "matrix")), codes)
    full = np.zeros((16, 256), dtype=np.uint16)
    trimmed = np.asarray(streams[".freq"])
    ptr = ctypes.c_void_p
    assert native.haas_expand_freq(ptr(trimmed.ctypes.data), 16, trimmed.shape[1], ptr(full.ctypes.data)) == 0
    np.testing.assert_array_equal(full, mobile.expand_frequencies(trimmed))
    weights["matrix.bins"] = mx.zeros_like(streams[".bins"])
    with pytest.raises(ValueError, match="corrupt"):
        mobile.decode_matrix(weights, "matrix")
    weights["matrix.bins"] = streams[".bins"][:1]
    with pytest.raises(ValueError, match="labels"):
        mobile.decode_matrix(weights, "matrix")
    del weights["matrix.bins"]
    with pytest.raises(ValueError, match="grouped"):
        mobile.decode_matrix(weights, "matrix")


@pytest.mark.parametrize("donor_indexed", [False, True])
def test_mix_transfers_group_labels_and_scales(tmp_path, native, monkeypatch, donor_indexed):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "mobile"))
    from mix import mix
    from repack import indexed_stream

    rng = np.random.default_rng(321)
    base, donor, out = (tmp_path / folder for folder in ("base", "donor", "out"))
    keys = [f"encoder.layers.{i}.feed_forward1.linear1.weight" for i in range(2)]
    profile = tmp_path / "scores.json"
    profile.write_text(json.dumps({"scores": {keys[0]: [0, 2048], keys[1]: [1, 2048]}}))
    expected = {}
    for folder, indexed, scale in [(base, not donor_indexed, 1), (donor, donor_indexed, 2)]:
        folder.mkdir()
        HaasConfig(mobile_format="haas-rans-v2").to_json(folder / "config.json")
        for file in ("LICENSE", "NOTICE", "tokenizer.model"):
            (folder / file).touch()
        weights = {}
        for i, key in enumerate(keys):
            q = rng.integers(-4, 5, size=(32, 64), dtype=np.int8)
            col = np.full(64, scale, np.float16)
            if indexed:
                weights.update({key + k: v for k, v in indexed_stream(q).items()})
            else:
                data, freq, sizes = mobile.pack_matrix(q, col)
                weights[key + ".codes"] = data
                weights[key + ".freq"] = mobile.trim_frequencies(freq)
                weights[key + ".lengths"] = sizes
            weights[key + ".row"] = mx.ones(32, dtype=mx.float16)
            weights[key + ".col"] = mx.array(col)
            if (folder == donor) == (i == 0):
                expected[key] = q * scale
        mx.save_safetensors(str(folder / "model.safetensors"), weights)
    mix(base, donor, profile, 1, out)
    mixed = mobile.restore(mx.load(str(out / "model.safetensors")))
    for key in keys:
        np.testing.assert_array_equal(np.asarray(mixed[key]), expected[key])


def test_exact_silence_skips_mobile_inference():
    from types import SimpleNamespace

    from haas_ja_local.pipeline import _decode_chunk

    backend = SimpleNamespace(config=HaasConfig(mobile_format="haas-rans-v1"))
    assert _decode_chunk(backend, np.zeros(80000, np.float32)) == []


def test_compact_load_matches_expanded(tiny_nemo, tmp_path, native):
    from dataclasses import replace

    convert_nemo_to_mlx(tiny_nemo, tmp_path)
    cfg = replace(HaasConfig.from_json(tmp_path / "config.json"), mobile_format="haas-rans-v1")
    cfg.to_json(tmp_path / "config.json")
    path = str(tmp_path / "model.safetensors")
    w = mx.load(path)
    rng = np.random.default_rng(123)
    for part in ("feed_forward1.linear1", "conv.pointwise_conv1"):
        k = "encoder.layers.0." + part + ".weight"
        shape = w.pop(k).shape
        q = rng.integers(-2, 3, size=(shape[0], shape[-1]), dtype=np.int8)
        col = rng.uniform(0.2, 1.1, size=shape[-1]).astype(np.float16)
        w[k + ".codes"], w[k + ".freq"], w[k + ".lengths"] = mobile.pack_matrix(q, col)
        w[k + ".row"] = mx.full(shape[:-1], 0.05, dtype=mx.float16)
        w[k + ".col"] = mx.array(col)
    mx.save_safetensors(path, w)
    compact = HaasMLX.load(tmp_path)
    expanded = HaasMLX.load(tmp_path, compact=False)
    mel = rng.standard_normal((cfg.n_mels, 64)).astype(np.float32)
    a = compact.encode(mel, 64)
    b = expanded.encode(mel, 64)
    assert mx.array_equal(a, b).item()
    compact.frame_ensemble = True
    assert compact.encode(mel, 64).shape == a.shape


def test_beam_one_matches_greedy(tiny_nemo, tmp_path):
    convert_nemo_to_mlx(tiny_nemo, tmp_path)
    model = HaasMLX.load(tmp_path)
    rng = np.random.default_rng(1234)
    encoded = mx.array(rng.normal(size=(8, model.config.d_model)).astype(np.float32))
    assert beam_tdt(model, encoded, 1) == greedy_tdt(model, encoded)
    assert beam_tdt(model, encoded[:0], 3) == []
    assert all(0 <= t.frame < len(encoded) for t in beam_tdt(model, encoded, 3))


def test_beam_search_calls_the_module_of_the_backend_it_is_given(tiny_nemo, tmp_path):
    """自作のバックエンドや、__getattr__で委譲してmoduleを差し替える代理でも、渡したものが使われる。"""
    convert_nemo_to_mlx(tiny_nemo, tmp_path / "mlx")
    model = HaasMLX.load(tmp_path / "mlx")
    encoded = mx.array(np.random.default_rng(0).standard_normal((12, model.config.d_model)).astype(np.float32))
    expected = {width: beam_tdt(model, encoded, width) for width in (1, 3, 6)}
    calls = []

    class Module:
        decoder = model.module.decoder

        def joint(self, *args):
            calls.append("joint")
            return model.module.joint(*args)

    class Custom:
        config, num_frames, init_state = model.config, model.num_frames, model.init_state
        module = Module()

    class Proxy:
        module = Module()

        def __getattr__(self, name):
            return getattr(model, name)

    assert expected[3]
    for backend in (Custom(), Proxy()):
        calls.clear()
        assert {width: beam_tdt(backend, encoded, width) for width in (1, 3, 6)} == expected
        assert calls
