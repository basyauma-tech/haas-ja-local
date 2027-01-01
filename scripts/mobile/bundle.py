"""Files, sizes and counts shared by the mobile bundle scripts."""

import shutil

from haas_ja_local.config import HaasConfig

# Quantized projection matrices: eleven per Conformer block.
PROJECTIONS_PER_LAYER = 11
MATRIX_COUNT = PROJECTIONS_PER_LAYER * HaasConfig.n_layers
MAX_BUNDLE_BYTES = 150_000_000
# Files shipped next to model.safetensors and config.json.
SIDE_FILES = ("tokenizer.model", "LICENSE", "NOTICE")


def copy_files(source, out, names=SIDE_FILES):
    for name in names:
        shutil.copyfile(source / name, out / name)


def bundle_bytes(out):
    return sum(p.stat().st_size for p in out.iterdir())
