"""Build a manifest using Google FLEURS ja_jp WAVs and normalized transcripts."""

import argparse
import json
import shutil
import tarfile
from pathlib import Path

from fleurs_data import FILE_COLUMN, SIZES, TEXT_COLUMN, tsv_fields


def prepare(source, out, split="test"):
    fields = tsv_fields((source / f"{split}.tsv").read_text(encoding="utf-8").splitlines())
    refs = {r[FILE_COLUMN]: r[TEXT_COLUMN] for r in fields}
    expected = SIZES[split]
    if len(refs) != expected or len(fields) != expected:
        raise ValueError(f"Expected all {expected} utterances")
    out.mkdir(parents=True, exist_ok=False)
    names = set()
    with tarfile.open(source / "audio" / f"{split}.tar.gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or name not in refs:
                continue
            if name in names or not name.endswith(".wav"):
                raise ValueError(name)
            names.add(name)
            with archive.extractfile(member) as src, (out / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
    if names != set(refs):
        raise ValueError("Missing FLEURS audio")
    manifest = "fleurs.jsonl" if split == "test" else f"{split}.jsonl"
    with (out / manifest).open("w", encoding="utf-8") as dest:
        for name in sorted(names):
            row = {"id": Path(name).stem, "audio": name, "text": refs[name]}
            print(json.dumps(row, ensure_ascii=False), file=dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=("test", "dev", "train"), default="test")
    args = parser.parse_args()
    prepare(args.source, args.out, args.split)
