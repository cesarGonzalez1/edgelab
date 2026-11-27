import json

from edgelab.data.manifest import sha256_file, write_manifest


def test_sha256_known_value(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_manifest_uses_file_names_only(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hello")
    out = tmp_path / "manifest.json"
    m = write_manifest([f], out)
    assert list(m) == ["x.txt"]
    assert json.loads(out.read_text()) == m
