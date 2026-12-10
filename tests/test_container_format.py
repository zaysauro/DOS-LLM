import struct

import pytest
import torch

from dosllm.container_format import (
    ContainerError,
    pack_checkpoint,
    read_container,
)
from dosllm.model import ByteTransformer, ModelConfig


def _checkpoint(path):
    config = ModelConfig(block_size=8, n_layer=1, n_head=2, n_embd=16)
    model = ByteTransformer(config)
    torch.save(
        {"config": config.to_dict(), "model": model.state_dict(), "profile": "test", "seed": 7},
        path,
    )


def test_container_round_trip_and_metadata(tmp_path):
    checkpoint = tmp_path / "tiny.pt"
    output = tmp_path / "tiny.doslm"
    _checkpoint(checkpoint)

    packed = pack_checkpoint(checkpoint, output)
    loaded = read_container(output)

    assert packed["bytes"] == output.stat().st_size
    assert struct.calcsize("<8sHHIIIQ32s") == 64
    assert output.read_bytes()[:8] == b"DOSLM\r\n\x1a"
    assert loaded["metadata"]["format"] == "DOSLM"
    assert loaded["metadata"]["format_version"] == 1
    assert loaded["metadata"]["config"]["vocab_size"] == 256
    assert len(loaded["tensors"]) == packed["tensor_count"]
    assert loaded["sha256"] == packed["sha256"]


def test_container_rejects_truncation(tmp_path):
    checkpoint = tmp_path / "tiny.pt"
    output = tmp_path / "tiny.doslm"
    _checkpoint(checkpoint)
    pack_checkpoint(checkpoint, output)
    output.write_bytes(output.read_bytes()[:-1])

    with pytest.raises(ContainerError, match="length"):
        read_container(output)


def test_container_rejects_payload_corruption(tmp_path):
    checkpoint = tmp_path / "tiny.pt"
    output = tmp_path / "tiny.doslm"
    _checkpoint(checkpoint)
    pack_checkpoint(checkpoint, output)
    data = bytearray(output.read_bytes())
    data[-1] ^= 0x01
    output.write_bytes(data)

    with pytest.raises(ContainerError, match="checksum"):
        read_container(output)


def test_container_rejects_wrong_magic(tmp_path):
    checkpoint = tmp_path / "tiny.pt"
    output = tmp_path / "tiny.doslm"
    _checkpoint(checkpoint)
    pack_checkpoint(checkpoint, output)
    data = bytearray(output.read_bytes())
    data[0] ^= 0x01
    output.write_bytes(data)

    with pytest.raises(ContainerError, match="magic"):
        read_container(output)


def test_container_rejects_unsupported_version(tmp_path):
    checkpoint = tmp_path / "tiny.pt"
    output = tmp_path / "tiny.doslm"
    _checkpoint(checkpoint)
    pack_checkpoint(checkpoint, output)
    data = bytearray(output.read_bytes())
    struct.pack_into("<H", data, 8, 2)
    output.write_bytes(data)

    with pytest.raises(ContainerError, match="version"):
        read_container(output)


def test_pack_inspect_cli_dispatch(tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "tiny.pt"
    output = tmp_path / "tiny.doslm"
    _checkpoint(checkpoint)
    pack_checkpoint(checkpoint, output)

    from dosllm.container_format import main

    monkeypatch.setattr("sys.argv", ["dosllm-container", "pack", "inspect", str(output)])
    main()

    assert "valid DOSLM v1" in capsys.readouterr().out
