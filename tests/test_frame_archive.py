"""Offline trace archive tests. Install zstandard to run these."""

import io
from zipfile import ZipFile

import pytest
from PIL import Image

pytest.importorskip("zstandard")
from tools.frame_archive import pack, read_frame


def test_random_access_across_groups(tmp_path):
    frames = []
    for i in range(25):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (i, 0, 0)).save(buf, format="JPEG")
        frames.append(buf.getvalue())
        (tmp_path / f"frame_{i:05d}.jpg").write_bytes(frames[-1])
    (tmp_path / "trace.jsonl").write_text("private")
    output = tmp_path / "frames.zip"
    pack(tmp_path, output)
    with ZipFile(output) as archive:
        assert "trace.jsonl" not in archive.namelist()
        assert "frame_00001.jpg.zst" in archive.namelist()
        for step in (24, 13, 0, 11, 12, 1, 23):
            assert read_frame(archive, step) == frames[step]
        with pytest.raises(KeyError):
            read_frame(archive, 25)
    with pytest.raises(FileExistsError):
        pack(tmp_path, output)
    assert (tmp_path / "frame_00001.jpg").read_bytes() == frames[1]


def test_missing_frames_do_not_renumber_steps(tmp_path):
    output = tmp_path / "frames.zip"
    with pytest.raises(ValueError, match="No saved frames"):
        pack(tmp_path, output)
    (tmp_path / "frame_00001.jpg").write_bytes(b"one")
    with pytest.raises(ValueError, match="consecutive"):
        pack(tmp_path, output)
    assert not output.exists()
