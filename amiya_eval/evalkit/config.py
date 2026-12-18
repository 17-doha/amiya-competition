"""Load the model list from configs/models.yaml."""

import os
from dataclasses import dataclass
from typing import List, Optional

import yaml


@dataclass
class ModelConfig:
    """Settings for one candidate model."""

    name: str
    model_id: str
    use_chat_template: bool = True
    dtype: str = "float16"
    quantization: str = "none"
    max_context: int = 8192
    supports_system_role: str = "auto"  # "true", "false" or "auto"
    trust_remote_code: bool = False
    batch_size: int = 8
    enabled: bool = True
    gated: str = ""
    verified: bool = True
    notes: str = ""


SMOKE_TEST_MODEL_NAME = "qwen2.5-0.5b-instruct"


def get_hf_token() -> Optional[str]:
    """Hugging Face token from the environment only. Never read from or written to a file."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def load_model_configs(yaml_path: str) -> List[ModelConfig]:
    """Read the YAML file and apply the `defaults` block to every model."""
    with open(yaml_path, encoding="utf-8") as yaml_file:
        raw = yaml.safe_load(yaml_file)
    defaults = raw.get("defaults", {})
    configs = []
    for entry in raw["models"]:
        merged = {**defaults, **entry}
        merged["supports_system_role"] = str(merged["supports_system_role"]).lower()
        configs.append(ModelConfig(**merged))
    return configs


def select_models(configs: List[ModelConfig], names: Optional[List[str]], smoke_test: bool) -> List[ModelConfig]:
    """Pick models by name; default is every enabled model. Smoke test uses the tiny model only."""
    if smoke_test:
        return [config for config in configs if config.name == SMOKE_TEST_MODEL_NAME]
    if names:
        by_name = {config.name: config for config in configs}
        missing = [name for name in names if name not in by_name]
        if missing:
            raise SystemExit(f"Unknown model name(s): {missing}. Available: {sorted(by_name)}")
        return [by_name[name] for name in names]
    return [config for config in configs if config.enabled and config.name != SMOKE_TEST_MODEL_NAME]
