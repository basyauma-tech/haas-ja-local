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
    "mlx": {"mlx_model", "mobile", "mobile_beam", "convert.mlx"},
    "onnxruntime": {"onnx_model", "convert.onnx"},
    "onnx": {"convert.onnx"},
}
# パッケージを読み込んだだけでは実装モジュールと推論ライブラリを読まない。関数の中のimportは使ってよい
LAZY_ONLY = {"pipeline", "cli", "__init__"}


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
            else:
                yield source, at_load
        else:
            inner = at_load and not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            stack.extend((child, inner) for child in ast.iter_child_nodes(node))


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
        elif top in HEAVY and module not in HEAVY[top]:
            found.append(f"{module}: {top}はimportできない")
        elif top in ("scripts", "benchlib"):
            found.append(f"{module}: scripts/はimportできない")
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
        ("decode", "from haas_ja_local import load_model"),
        ("cli", "from haas_ja_local.convert.onnx import export_onnx"),
        ("new_module", ""),
    ],
)
def test_violation_is_detected(module, source):
    assert violations(module, source)
