"""Unpack per-group zstd-compressed MSL shaders into flat compilable `.metal` files."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

_PACKED_SUFFIX = ".msl.zst"
_DICTIONARY_FILE = "msl.dict"
_SPEC_ID_RE = re.compile(r"AVD_SPEC_([0-9]+)")
_U32_MAX = 0xFFFF_FFFF


def spec_ids(msl: str) -> list[int]:
    """Return all unique `AVD_SPEC_<u32>` IDs referenced in `msl`, sorted ascending."""
    found: set[int] = set()
    for match in _SPEC_ID_RE.finditer(msl):
        value = int(match.group(1))
        if value <= _U32_MAX:
            found.add(value)
    return sorted(found)


def _collect_groups(packed_dir: Path) -> list[tuple[Path, list[tuple[str, Path]]]]:
    """Discover per-group `.msl.zst` files, rejecting duplicates across groups."""
    group_dirs = sorted(
        (entry for entry in packed_dir.iterdir() if not entry.is_symlink() and entry.is_dir()),
        key=lambda path: path.name,
    )

    seen: dict[str, str] = {}
    groups: list[tuple[Path, list[tuple[str, Path]]]] = []

    for group_dir in group_dirs:
        entries: list[tuple[str, Path]] = []
        files = sorted(
            (
                entry
                for entry in group_dir.iterdir()
                if not entry.is_symlink() and entry.is_file() and entry.name.endswith(_PACKED_SUFFIX)
            ),
            key=lambda path: path.name,
        )
        if not files:
            continue

        for file_path in files:
            name = file_path.name[: -len(_PACKED_SUFFIX)]
            previous_group = seen.get(name)
            if previous_group is not None:
                msg = (
                    f"duplicate packed MSL entry '{name}' in groups '{previous_group}' and '{group_dir.name}'"
                )
                raise SystemExit(msg)
            seen[name] = group_dir.name
            entries.append((name, file_path))

        groups.append((group_dir, entries))

    if not seen:
        raise SystemExit(f"no packed MSL files found in {packed_dir}")

    return groups


def _decompress_group(group_dir: Path, files: Sequence[Path], raw_group_dir: Path) -> None:
    """Decompress one group's `.msl.zst` files into `raw_group_dir` via a single `zstd` call."""
    raw_group_dir.mkdir(parents=True, exist_ok=True)
    dict_path = group_dir / _DICTIONARY_FILE

    cmd: list[str] = ["zstd", "-d", "-q", "--output-dir-flat", str(raw_group_dir)]
    if dict_path.is_file() and not dict_path.is_symlink():
        cmd.extend(["-D", str(dict_path)])
    cmd.append("--")
    cmd.extend(str(path) for path in files)

    try:
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise SystemExit("zstd binary not found in PATH") from exc

    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise SystemExit(f"zstd decompression failed for group '{group_dir.name}': {detail}")


def dump_msl(packed_dir: Path, output_dir: Path) -> int:
    """Unpack every `.msl.zst` in `packed_dir` into `<output_dir>/<name>.metal`."""
    if not packed_dir.is_dir():
        raise SystemExit(f"packed shader directory does not exist: {packed_dir}")

    groups = _collect_groups(packed_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    with tempfile.TemporaryDirectory(prefix="dump-msl-") as tmp_root:
        tmp_root_path = Path(tmp_root)
        for group_dir, entries in groups:
            raw_group_dir = tmp_root_path / group_dir.name
            _decompress_group(group_dir, [file_path for _, file_path in entries], raw_group_dir)

            for name, _ in entries:
                raw_path = raw_group_dir / f"{name}.msl"
                source = raw_path.read_bytes().decode("utf-8")
                defines = "".join(f"#define AVD_SPEC_{spec_id} 1\n" for spec_id in spec_ids(source))
                metal_path = output_dir / f"{name}.metal"
                metal_path.write_bytes((defines + source).encode("utf-8"))
                written += 1

    return written


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for unpacking packed MSL blobs."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        raise SystemExit("usage: dump_msl.py <packed_dir> <output_dir>")

    packed_dir = Path(args[0])
    output_dir = Path(args[1])
    count = dump_msl(packed_dir, output_dir)
    print(f"unpacked {count} MSL files into {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
