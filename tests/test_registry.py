import torch

from dosllm.model import ByteTransformer, ModelConfig
from dosllm.registry import import_checkpoint, list_models, remove_model, resolve_checkpoint


def test_registry_import_list_resolve_remove(tmp_path, monkeypatch):
    monkeypatch.setenv("DOSLLM_HOME", str(tmp_path / "dosllm-home"))
    config = ModelConfig(block_size=8, n_layer=1, n_head=2, n_embd=16)
    model = ByteTransformer(config)
    source = tmp_path / "tiny.pt"
    torch.save({"config": config.to_dict(), "model": model.state_dict(), "profile": "test"}, source)

    record = import_checkpoint(source, model_id="test-model")
    assert record["id"] == "test-model"
    assert len(list_models()) == 1
    assert resolve_checkpoint("test-model").is_file()

    remove_model("test-model")
    assert list_models() == []
