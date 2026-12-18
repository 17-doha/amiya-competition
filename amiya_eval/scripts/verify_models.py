"""Check that every model id in configs/models.yaml exists on the Hub (uses HF_TOKEN from the environment)."""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from huggingface_hub import HfApi  # noqa: E402

from evalkit.config import get_hf_token, load_model_configs  # noqa: E402


def main() -> None:
    token = get_hf_token()
    print("HF_TOKEN:", "set" if token else "NOT set (gated/private repos will look missing)")
    api = HfApi(token=token)
    for config in load_model_configs(os.path.join(PROJECT_ROOT, "configs", "models.yaml")):
        try:
            info = api.model_info(config.model_id)
            print(f"OK       {config.model_id}  gated={info.gated}")
        except Exception as error:
            print(f"MISSING  {config.model_id}  ({type(error).__name__})")


if __name__ == "__main__":
    main()
