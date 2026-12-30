"""Pack --save-frames JPEGs offline, with direct lookup by trace step."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import zstandard as zstd

# Group size is part of the archive format. Each group is independently readable.
GROUP = 12


def _name(step: int) -> str:
    return f"frame_{step:05d}.jpg"


def _dictionary(jpeg: bytes) -> zstd.ZstdCompressionDict:
    return zstd.ZstdCompressionDict(jpeg, dict_type=zstd.DICT_TYPE_RAWCONTENT)


def read_frame(archive: ZipFile, step: int) -> bytes:
    """Return the original JPEG, reading at most two ZIP entries."""
    name = _name(step)
    try:
        return archive.read(name)
    except KeyError:
        payload = archive.read(name + ".zst")
    base = archive.read(_name(step - step % GROUP))
    return zstd.ZstdDecompressor(dict_data=_dictionary(base)).decompress(payload)


def pack(run: Path, output: Path) -> None:
    frames = sorted(run.glob("frame_*.jpg"), key=lambda p: int(p.stem[6:]))
    if not frames:
        raise ValueError("No saved frames in this run")
    if any(p.name != _name(i) for i, p in enumerate(frames)):
        raise ValueError("Expected consecutive frames starting at frame_00000.jpg")

    # Store every twelfth JPEG verbatim. Other steps only depend on this base.
    with output.open("xb") as dest:
        try:
            with ZipFile(dest, "w") as archive:
                for step, path in enumerate(frames):
                    data = path.read_bytes()
                    if step % GROUP == 0:
                        encoder = zstd.ZstdCompressor(
                            dict_data=_dictionary(data), write_checksum=True
                        )
                    else:
                        packed = encoder.compress(data)
                        if len(packed) < len(data):
                            archive.writestr(path.name + ".zst", packed)
                            continue
                    archive.writestr(path.name, data)
        except BaseException:
            dest.close()
            output.unlink()
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("pack")
    create.add_argument("run", type=Path)
    create.add_argument("archive", type=Path)
    read = commands.add_parser("read")
    read.add_argument("archive", type=Path)
    read.add_argument("step", type=int)
    read.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.run, args.archive)
    else:
        with ZipFile(args.archive) as archive:
            data = read_frame(archive, args.step)
        with args.output.open("xb") as dest:
            dest.write(data)


if __name__ == "__main__":
    main()
