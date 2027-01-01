"""層と依存の向きの検査。規則は設計書（docs/superpowers/specs/2026-11-08-haas-ja-local-design.md）の§2.1.1。"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src" / "haas_ja_local"

# 下の層ほど小さい数。importしてよいのは自分より下の層だけ
LAYERS = {
    **dict.fromkeys(("config", "audio", "hashing", "longform", "tokenizer"), 0),
    **dict.fromkeys(("architecture", "features", "decode", "nemo_checkpoint"), 1),
    **dict.fromkeys(("torch_model", "mlx_model", "onnx_model", "mobile", "mobile_beam"), 2),
    **dict.fromkeys(("pipeline", "convert", "convert.mlx", "convert.onnx"), 3),
    **dict.fromkeys(("cli", "__init__"), 4),
}
SAME_LAYER = {("mlx_model", "mobile")}
# 推論ライブラリをimportしてよいモジュール
HEAVY = {
    "torch": {"torch_model", "nemo_checkpoint", "convert.mlx", "convert.onnx"},
    "torchaudio": set(),
    "safetensors.torch": {"convert.mlx"},
    "mlx": {"mlx_model", "mobile", "mobile_beam", "convert.mlx"},
    "onnxruntime": {"onnx_model", "convert.onnx"},
    "onnx": {"convert.onnx"},
}
# パッケージを読み込んだだけでは実装モジュールと推論ライブラリを読まない。関数の中のimportは使ってよい
LAZY_ONLY = {"pipeline", "cli", "__init__"}
# 推論ライブラリを関数の中でだけimportするモジュール
LAZY_HEAVY = {"nemo_checkpoint", "convert.mlx"}
SCRIPTS = {"scripts"} | {p.stem for p in (SRC.parents[1] / "scripts").rglob("*.py")}


def _module_name(path: Path) -> str:
    parts = path.relative_to(SRC).with_suffix("").parts
    return ".".join(p for p in parts if p != "__init__") or "__init__"


def _imports(module: str, tree: ast.Module):
    """(importする名前, 読み込み時に実行されるか)を返す。相対importは絶対名にする。"""
    package = ["haas_ja_local", *module.split(".")[:-1]]
    if module == "convert":
        package = ["haas_ja_local", "convert"]
    stack = [(node, True) for node in tree.body]
    while stack:
        node, at_load = stack.pop()
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            func = node.func
            if getattr(func, "attr", getattr(func, "id", None)) in ("import_module", "__import__"):
                yield str(node.args[0].value), at_load
        if isinstance(node, ast.Import):
            yield from ((alias.name, at_load) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            source = ".".join([*base, *([node.module] if node.module else [])])
            if source in ("haas_ja_local", "haas_ja_local.convert"):
                prefix = source.removeprefix("haas_ja_local").lstrip(".")
                for alias in node.names:
                    name = f"{prefix}.{alias.name}".lstrip(".")
                    if alias.name != "__version__":  # 版の文字列はどの層からも読める
                        yield (f"haas_ja_local.{name}" if name in LAYERS else source, at_load)
            elif source.partition(".")[0] == "haas_ja_local":
                yield source, at_load
            else:  # from safetensors import torch のような書き方も名前の全体で見る
                yield from ((f"{source}.{alias.name}", at_load) for alias in node.names)
        else:
            inner = at_load and not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda)
            typing_only = isinstance(node, ast.If) and "TYPE_CHECKING" in (
                getattr(node.test, "id", None),
                getattr(node.test, "attr", None),
            )
            for child in ast.iter_child_nodes(node):
                # 型検査のときだけの本体は実行されない。elseの側は実行される
                stack.append((child, inner and not (typing_only and child in node.body)))


def violations(module: str, source: str) -> list[str]:
    if module not in LAYERS:
        return [f"{module}: LAYERSに層を書く"]
    found = []
    for name, at_load in _imports(module, ast.parse(source)):
        top, _, rest = name.partition(".")
        if top == "haas_ja_local":
            target = rest or "__init__"
            if target not in LAYERS:
                found.append(f"{module}: {target}の層がLAYERSに無い")
            elif LAYERS[target] >= LAYERS[module] and (module, target) not in SAME_LAYER:
                if not (module.startswith("convert") and target.startswith("convert")):
                    found.append(f"{module}: {target}は同じか上の層")
            elif at_load and module in LAZY_ONLY and (LAYERS[target] == 2 or target.startswith("convert")):
                found.append(f"{module}: {target}は関数の中でimportする")
        elif top in SCRIPTS:
            found.append(f"{module}: scripts/はimportできない")
        else:
            for heavy, allowed in HEAVY.items():
                if name != heavy and not name.startswith(f"{heavy}."):
                    continue
                if module not in allowed:
                    found.append(f"{module}: {heavy}はimportできない")
                elif at_load and module in LAZY_HEAVY:
                    found.append(f"{module}: {heavy}は関数の中でimportする")
    return found


def test_package_layers():
    modules = {_module_name(p): p.read_text(encoding="utf-8") for p in SRC.rglob("*.py")}
    assert set(modules) == set(LAYERS)
    assert [v for name, source in modules.items() for v in violations(name, source)] == []


@pytest.mark.parametrize(
    ("module", "source"),
    [
        ("config", "from haas_ja_local.decode import Backend"),
        ("decode", "from haas_ja_local import pipeline"),
        ("mlx_model", "def f():\n    from haas_ja_local.pipeline import transcribe"),
        ("torch_model", "from haas_ja_local import mlx_model"),
        ("onnx_model", "from .torch_model import HaasTorch"),
        ("pipeline", "from haas_ja_local.mlx_model import HaasMLX"),
        ("pipeline", "import mlx.core as mx"),
        ("decode", "if True:\n    import torch"),
        ("config", "import benchlib"),
        ("config", "from bundle import copy_files"),
        ("decode", 'def f():\n    importlib.import_module("haas_ja_local.pipeline")'),
        ("decode", '__import__("torch")'),
        ("nemo_checkpoint", "import torch"),
        ("features", "import torchaudio"),
        ("torch_model", "import safetensors.torch"),
        ("torch_model", "from safetensors import torch as st"),
        ("nemo_checkpoint", "if TYPE_CHECKING:\n    pass\nelse:\n    import torch"),
        ("convert.mlx", "import torch"),
        ("decode", "from haas_ja_local import load_model"),
        ("cli", "from haas_ja_local.convert.onnx import export_onnx"),
        ("new_module", ""),
    ],
)
def test_violation_is_detected(module, source):
    assert violations(module, source)
