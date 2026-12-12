"""Export objects and sinks (`nnsight.sink`); no GPU needed.

The S3 test runs against the bucket named by ``NNSIGHT_TEST_S3_BUCKET`` at
``NNSIGHT_TEST_S3_ENDPOINT`` (a MinIO container, for instance), and is skipped
without them.
"""

import os
import uuid

import pytest
import torch

from nnsight.sink import LocalSink, read_saves, read_tensors, saves_object, tensors_object


def _staged(tmp_path, tensors):
    """Write ``tensors`` end to end into one file, as the export store does; return their parts."""
    path = tmp_path / "0.bin"
    parts, offset = [], 0
    with open(path, "wb") as file:
        file.write(b"\xff" * 100)  # another record's bytes ahead of these
        offset = 100
        for tensor in tensors:
            data = tensor.contiguous().view(torch.uint8).numpy().tobytes()
            file.write(data)
            parts.append((str(path), offset, len(data)))
            offset += len(data)
    return parts


TENSORS = {
    "resid_t0": torch.randn(5, 7).to(torch.bfloat16),
    "attn_t1.0": torch.arange(12, dtype=torch.int32).view(3, 4),
    "attn_t1.1": torch.tensor([True, False, True]),
    "empty_t2": torch.empty(0, 16, dtype=torch.float16),
}


def _object(tmp_path):
    parts = _staged(tmp_path, TENSORS.values())
    stream, size = tensors_object(
        [(name, part, list(tensor.shape), str(tensor.dtype)) for (name, tensor), part in zip(TENSORS.items(), parts)]
    )
    data = stream.read()
    assert len(data) == size
    return data


def test_an_object_is_a_safetensors_file_any_reader_opens(tmp_path):
    from safetensors.torch import load

    loaded = load(_object(tmp_path))
    for name, tensor in TENSORS.items():
        assert torch.equal(loaded[name], tensor)


def test_tensors_read_by_range_and_a_sequence_by_its_name(tmp_path):
    data = _object(tmp_path)
    ranges = []

    def fetch(start, length):
        ranges.append((start, length))
        return data[start : start + length]

    values = read_tensors(fetch, ["resid_t0", "attn_t1", "empty_t2"])
    assert torch.equal(values["resid_t0"], TENSORS["resid_t0"])
    assert [value.tolist() for value in values["attn_t1"]] == [TENSORS["attn_t1.0"].tolist(), TENSORS["attn_t1.1"].tolist()]
    assert values["empty_t2"].shape == (0, 16)
    # The header, then one range per non-empty tensor: no whole-object download.
    assert sum(length for _, length in ranges) < len(data) + 8


def test_a_corrupted_download_is_refused(tmp_path):
    data = bytearray(_object(tmp_path))
    data[-20] ^= 0xFF  # inside the last non-empty tensor

    with pytest.raises(ValueError, match="checksum"):
        read_tensors(lambda start, length: bytes(data[start : start + length]), ["attn_t1"])


def test_a_missing_tensor_is_a_key_error(tmp_path):
    data = _object(tmp_path)
    with pytest.raises(KeyError):
        read_tensors(lambda start, length: data[start : start + length], ["mlp_t9"])


def test_saves_of_any_structure_round_trip_and_corruption_is_caught():
    saves = {"logits": torch.randn(2, 3), "meta": {"layer": 4, "names": ["a", "b"]}, "pair": (torch.ones(2), "x")}
    data = saves_object(saves)
    back = read_saves(data)
    assert torch.equal(back["logits"], saves["logits"]) and back["meta"] == saves["meta"]
    assert torch.equal(back["pair"][0], saves["pair"][0]) and back["pair"][1] == "x"
    broken = bytearray(data)
    broken[-1] ^= 0xFF
    with pytest.raises(ValueError, match="checksum"):
        read_saves(broken)


def test_the_local_sink_stores_lists_and_deletes(tmp_path):
    from nnsight.sink import Parts

    sink = LocalSink(str(tmp_path / "objects"))
    sink.put("owner_a/batch.safetensors", Parts([b"0123456789"]), 10)
    assert sink.read("owner_a/batch.safetensors", 3, 4) == b"3456"
    assert [key for key, _ in sink.listing()] == ["owner_a/batch.safetensors"]
    sink.delete("owner_a/batch.safetensors")
    with pytest.raises(KeyError):
        sink.read("owner_a/batch.safetensors", 0, 1)
    with pytest.raises(KeyError):
        sink.read("../escape", 0, 1)


@pytest.mark.skipif(not os.environ.get("NNSIGHT_TEST_S3_BUCKET"), reason="no S3 store configured")
def test_an_s3_object_downloads_through_its_presigned_url_and_goes_on_delete(tmp_path):
    from nnsight.sink import S3Sink, fetch_url

    sink = S3Sink(os.environ["NNSIGHT_TEST_S3_BUCKET"], endpoint_url=os.environ.get("NNSIGHT_TEST_S3_ENDPOINT"))
    key = f"test/{uuid.uuid4().hex}.safetensors"
    data = _object(tmp_path)
    parts = _staged(tmp_path, TENSORS.values())
    stream, size = tensors_object(
        [(name, part, list(tensor.shape), str(tensor.dtype)) for (name, tensor), part in zip(TENSORS.items(), parts)]
    )
    sink.put(key, stream, size)
    url = sink.url(key)
    values = read_tensors(lambda start, length: fetch_url(url, start, length), ["resid_t0", "attn_t1"])
    assert torch.equal(values["resid_t0"], TENSORS["resid_t0"])
    assert key in [listed for listed, _ in sink.listing()]
    assert sink.read(key, 0, len(data)) == data
    sink.delete(key)
    with pytest.raises(KeyError, match="gone"):
        fetch_url(url, 0, 8)
