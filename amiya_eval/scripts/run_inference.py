"""Generate outputs for one or more models and save them as JSONL (resumable).

Examples:
  python scripts/run_inference.py --models llama-3.1-8b-instruct
  python scripts/run_inference.py --all
  python scripts/run_inference.py --smoke-test
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evalkit.config import load_model_configs, select_models  # noqa: E402
from evalkit.inference import GenerationSettings, run_model  # noqa: E402
from evalkit.prompts import PROMPT_MODES  # noqa: E402
from evalkit.tasks import ALL_TASKS  # noqa: E402

DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "..", "al-qasida", "data_processing", "data")
DEFAULT_PREFIX_PATH = os.path.join(PROJECT_ROOT, "data", "alqasida_5shot_prefixes.json")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "models.yaml"))
    parser.add_argument("--models", nargs="+", help="model names from the YAML file")
    parser.add_argument("--all", action="store_true", help="run every enabled model")
    parser.add_argument("--prompt-modes", nargs="+", default=PROMPT_MODES, choices=PROMPT_MODES)
    parser.add_argument("--tasks", nargs="+", default=[task.task_id for task in ALL_TASKS])
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="AL-QASIDA data_processing/data folder")
    parser.add_argument("--five-shot-prefixes", default=DEFAULT_PREFIX_PATH)
    parser.add_argument("--results-dir", default=os.path.join(PROJECT_ROOT, "results"))
    parser.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--do-sample", action="store_true", help="sample instead of greedy decoding")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-prompts", type=int, default=0, help="seeded random subsample per task (0 = all)")
    parser.add_argument("--batch-size", type=int, default=None, help="override the batch size from the YAML file")
    parser.add_argument("--quantization", choices=["none", "4bit", "8bit"], help="override the YAML setting for all chosen models")
    parser.add_argument("--smoke-test", action="store_true", help="tiny model, 5 prompts per task, results_smoke/")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.smoke_test:
        args.max_prompts = 5
        args.results_dir = os.path.join(PROJECT_ROOT, "results_smoke")
        args.max_new_tokens = min(args.max_new_tokens, 64)
    if not (args.smoke_test or args.all or args.models):
        raise SystemExit("Choose --models NAME [NAME ...], --all, or --smoke-test.")

    configs = select_models(load_model_configs(args.config), args.models, args.smoke_test)
    if args.quantization:
        for config in configs:
            config.quantization = args.quantization
    settings = GenerationSettings(
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
    )
    for config in configs:  # one model at a time; run_model frees GPU memory at the end
        print(f"=== {config.name} ({config.model_id}) ===", flush=True)
        try:
            run_model(
                config=config,
                task_ids=args.tasks,
                prompt_modes=args.prompt_modes,
                data_dir=args.data_dir,
                results_dir=args.results_dir,
                five_shot_prefix_path=args.five_shot_prefixes,
                settings=settings,
                backend=args.backend,
                max_prompts=args.max_prompts,
                batch_size=args.batch_size,
            )
        except Exception as error:  # keep going with the next model during an overnight run
            if args.smoke_test:
                raise
            print(f"!!! {config.name} FAILED: {error!r}", flush=True)


if __name__ == "__main__":
    main()
