import json

import torch

from dosllm.export import main
from dosllm.model import ByteTransformer, ModelConfig


def test_export_writes_valid_manifest_with_trailing_newline(tmp_path, monkeypatch):
    config = ModelConfig(block_size=8, n_layer=1, n_head=2, n_embd=16)
    model = ByteTransformer(config)
    checkpoint = tmp_path / "tiny.pt"
    output = tmp_path / "export"
    torch.save({"config": config.to_dict(), "model": model.state_dict()}, checkpoint)

    monkeypatch.setattr(
        "sys.argv",
        ["dosllm-export", "--checkpoint", str(checkpoint), "--out", str(output)],
    )
    main()

    manifest_path = output / "manifest.json"
    raw = manifest_path.read_bytes()
    assert raw.endswith(b"\n")
    manifest = json.loads(raw)
    assert manifest["format"] == "DOSLLM-INT8-TENSORS"
    assert manifest["tensor_payload_bytes"] > 0
