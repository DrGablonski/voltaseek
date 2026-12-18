"""Create a separate Flash DSpark MXFP4 expert pack from a matching original GGUF."""
import argparse
import math
import os
from pathlib import Path
import shutil
import tempfile

from drafter_from_gguf import manifest


def overlay(lines, info, source, blocks):
    expected = {f"mtp.{b}.ffn.experts.{i}.w{r}.weight"
                for b in blocks for i in range(128) for r in (1, 2, 3)}
    if not expected or not set(blocks) <= {0, 1, 2} or any(c.isspace() for c in source):
        raise ValueError("invalid block selection or file name")
    table = {r[0]: r for r in info["tensors"] if r[0] in expected}
    if set(table) != expected:
        raise ValueError("incomplete MXFP4 experts")
    files = [int(l.split()[1]) for l in lines if l.startswith("file ")]
    if not files or files != list(range(len(files))):
        raise ValueError("expected contiguous file IDs")
    output, seen = [], set()
    delta = 0
    for line in lines:
        cols = line.split()
        if len(cols) > 1 and cols[0] == "t" and cols[1] in expected:
            name = cols[1]
            _, kind, offset, size, dims = table[name]
            shape = list(map(int, cols[6:]))
            if (name in seen or cols[2] != "IQ2_XXS" or shape != dims or kind != "MXFP4"
                    or size * 32 != math.prod(shape) * 17 or int(cols[5]) * 256 != math.prod(shape) * 66
                    or offset < 0 or offset + size > info["source_size"]):
                raise ValueError(f"incompatible or duplicate tensor {name}")
            seen.add(name)
            delta += size - int(cols[5])
            line = " ".join(["t", name, kind, str(len(files)), str(offset), str(size), *cols[6:]])
        output.append(line)
    if seen != expected:
        raise ValueError("incomplete IQ2_XXS input")
    for b in blocks:
        for r in (1, 2, 3):
            group = [table[f"mtp.{b}.ffn.experts.{i}.w{r}.weight"] for i in range(128)]
            if any(a[2] + a[3] != z[2] for a, z in zip(group, group[1:])):
                raise ValueError("non-contiguous MXFP4 expert group")
    output.insert(len(files), f"file {len(files)} {source}")
    return output, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--blocks", nargs="+", type=int, choices=range(3), default=[0, 1, 2])
    args = parser.parse_args()
    base = args.pack.resolve(strict=True)
    source = args.gguf.resolve(strict=True)
    if args.out.exists() or args.out.is_symlink() or base in args.out.resolve().parents:
        parser.error("choose a new path outside the source pack")
    cfg = dict(l.split(maxsplit=1) for l in (base / "ds4.txt").read_text().splitlines() if len(l.split()) >= 2)
    info = manifest(source)
    for k, v in info["config"].items():
        if cfg.get(k) != (",".join(map(str, v)) if isinstance(v, list) else str(v)):
            parser.error(f"drafter configuration mismatch for {k}")
    model = Path(cfg["model_dir"])
    if not model.is_absolute() or not model.is_dir():
        parser.error("model_dir must point to an existing absolute directory")
    lines, delta = overlay((base / "tensors.txt").read_text().splitlines(), info,
                           os.path.relpath(source, model), set(args.blocks))
    # No new weight payload, no writes through the original pack or shared state.
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        path = Path(tmp) / "pack"
        path.mkdir()
        (path / "tensors.txt").write_text("\n".join(lines) + "\n")
        for name in ("ds4.txt", "engram.bin", "expert-profile.bin", "lane-times.txt"):
            if (base / name).is_file():
                shutil.copyfile(base / name, path / name)
        (path / "tokenizer").symlink_to(base / "tokenizer", target_is_directory=True)
        path.rename(args.out)
    print(f"MXFP4 blocks {sorted(set(args.blocks))}, additional expert bytes {delta}")


if __name__ == "__main__":
    main()
