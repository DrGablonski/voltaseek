"""Reproduce the CPU sensitivity test using six files already in Maya.

Run from any directory with the path to the CMake draft_extension_test
executable. No model or production data. CSV goes to standard output.
"""
import argparse
import pathlib
import re
import struct
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = (
    "src/core/glm_model.cu",
    "src/core/glm_dflash.cu",
    "src/kernels/cuda/glm_fast.cu",
    "serve/server.py",
    "docs/AMD_MAYA.md",
    "tools/strata_tokenizer.py",
)


def split(data):
    # This deterministic lexical split is a stand-in for the model tokenizer.
    pieces = re.findall(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\w\s]| ?_|\n|[ \t]+(?=\s)|\s", data)
    assert "".join(pieces) == data
    table = {}
    return [table.setdefault(t, len(table) + 1) for t in pieces]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=pathlib.Path)
    parser.add_argument("--weak", action="store_true", help="use 75/65/55 percent instead of 90/80/70")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        paths = []
        for i, name in enumerate(FILES):
            ids = split((ROOT / name).read_bytes().decode("utf-8"))
            path = pathlib.Path(work) / f"{i}.ids"
            path.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
            paths.append(path)
        subprocess.run([args.executable.resolve(), "--weak" if args.weak else "--replay", *paths], check=True)


if __name__ == "__main__":
    main()
