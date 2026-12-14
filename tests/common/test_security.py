from unittest.mock import Mock

import pytest

from whetstone.core.corpus import Corpus
from whetstone.core.module import BaseState, ModuleRegistry, StatefulModule
from whetstone.modules.models import hf_transformers
import whetstone.utils as utils


class _TestState(BaseState):
    def __init__(self, instance, persisted_data=None):
        self.instance = instance
        self.value = (persisted_data or {}).get("value")


class _TestModule(StatefulModule[_TestState]):
    pass


def test_unsafe_dynamic_instantiate_is_not_exposed():
    assert not hasattr(utils, "instantiate")


def test_corpus_rejects_paths_outside_working_directory(
    dummy_objective,
    tmp_path,
    monkeypatch,
):
    working_directory = tmp_path / "run"
    working_directory.mkdir()
    monkeypatch.chdir(working_directory)

    with pytest.raises(ValueError, match="inside the working directory"):
        Corpus(
            objective=dummy_objective,
            initial_inputs=["a"],
            corpus_dir=tmp_path / "external-corpus",
        )


def test_corpus_save_preserves_unrelated_files(corpus):
    corpus_path = corpus._validated_corpus_path()
    corpus_path.mkdir()
    unrelated_file = corpus_path / "notes.txt"
    unrelated_file.write_text("keep me")

    corpus.save()

    assert unrelated_file.read_text() == "keep me"
    assert list(corpus_path.glob("*.json"))


def test_rehydrate_uses_only_the_instances_expected_state_type():
    instance_id = "security-test-instance"
    instance = _TestModule()
    ModuleRegistry._instances[instance_id] = instance

    try:
        with pytest.raises(ValueError, match="Unexpected state class"):
            ModuleRegistry.rehydrate_state(
                {
                    instance_id: {
                        "state_class": "malicious_package.Payload",
                        "state": {"value": "unsafe"},
                    }
                }
            )

        expected_name = f"{_TestModule.__module__}.{_TestState.__name__}"
        ModuleRegistry.rehydrate_state(
            {
                instance_id: {
                    "state_class": expected_name,
                    "state": {"value": "safe"},
                }
            }
        )

        assert isinstance(instance.state, _TestState)
        assert instance.state.value == "safe"
    finally:
        ModuleRegistry._instances.pop(instance_id, None)
        ModuleRegistry._state_cache.pop(instance_id, None)


def test_hugging_face_loading_explicitly_disables_remote_code(monkeypatch):
    tokenizer = Mock()
    loaded_model = Mock()
    loaded_model.to.return_value = loaded_model
    tokenizer_loader = Mock(return_value=tokenizer)
    model_loader = Mock(return_value=loaded_model)
    monkeypatch.setattr(
        hf_transformers.AutoTokenizer,
        "from_pretrained",
        tokenizer_loader,
    )
    monkeypatch.setattr(
        hf_transformers.AutoModelForCausalLM,
        "from_pretrained",
        model_loader,
    )

    hf_transformers.HFTransformersModel(
        model_name="trusted/model",
        revision="pinned-revision",
        device="cpu",
    )

    expected_kwargs = {
        "revision": "pinned-revision",
        "trust_remote_code": False,
        "use_safetensors": True,
    }
    tokenizer_loader.assert_called_once_with("trusted/model", **expected_kwargs)
    model_loader.assert_called_once_with("trusted/model", **expected_kwargs)
