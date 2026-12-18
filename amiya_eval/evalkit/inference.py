"""Text generation: vLLM when available, otherwise Hugging Face transformers.

Inference only writes JSONL files. Scoring is a separate step (see scoring.py)
and reads those files, so nothing here needs the ALDi/NADI/fastText models.
"""

import gc
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from evalkit.config import ModelConfig, get_hf_token
from evalkit.prompts import (
    BuiltPrompt,
    PROMPT_MODES,
    active_prompt_modes,
    build_prompt,
    load_five_shot_prefix,
    merge_system_into_user,
)
from evalkit.tasks import ALL_TASKS, PromptItem, Task, load_task_items


@dataclass
class GenerationSettings:
    """Decoding settings shared by all models. Greedy by default."""

    max_new_tokens: int = 256
    do_sample: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    seed: int = 0


@dataclass
class GenerationResult:
    """One generated answer."""

    output: str
    num_new_tokens: int
    prompt_truncated: bool


def prompt_hash(text: str) -> str:
    """Short fingerprint of a raw dataset prompt, used to detect changed data on resume."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- Hugging Face backend
class HFGenerator:
    """Batched generation with transformers. Works on CPU, fp16 GPU and 4-bit GPU."""

    backend_name = "hf"

    def __init__(self, config: ModelConfig, settings: GenerationSettings) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.settings = settings
        self.torch = torch
        token = get_hf_token()
        has_gpu = torch.cuda.is_available()

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_id, token=token, trust_remote_code=config.trust_remote_code
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: Dict[str, object] = {"token": token, "trust_remote_code": config.trust_remote_code}
        dtype_name = config.dtype
        if not has_gpu and dtype_name != "float32":
            print(f"  No GPU found: loading {config.name} in float32 instead of {dtype_name}.", flush=True)
            dtype_name = "float32"
        model_kwargs["torch_dtype"] = getattr(torch, dtype_name)

        if config.quantization in ("4bit", "8bit"):
            if not has_gpu:
                raise RuntimeError("bitsandbytes quantization needs a CUDA GPU; use quantization: none on CPU.")
            from transformers import BitsAndBytesConfig

            if config.quantization == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=getattr(torch, dtype_name),
                    llm_int8_enable_fp32_cpu_offload=True,  # lets a 4 GB GPU spill layers to the CPU
                )
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        if has_gpu:
            model_kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(config.model_id, **model_kwargs).eval()
        if not has_gpu:
            self.model.to("cpu")
        self.input_device = next(self.model.parameters()).device

    def _render(self, built_prompt: BuiltPrompt) -> Tuple[str, bool]:
        """Return (text, is_chat_rendered). Chat messages go through the chat template."""
        if isinstance(built_prompt, str):
            return built_prompt, False
        messages = built_prompt
        if self.config.supports_system_role == "false":
            messages = merge_system_into_user(messages)
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception as template_error:
            if self.config.supports_system_role == "auto" and messages and messages[0]["role"] == "system":
                messages = merge_system_into_user(messages)
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                raise template_error
        return text, True

    def _encode(self, built_prompt: BuiltPrompt) -> Tuple[List[int], bool]:
        """Token ids for one prompt, cut on the left when too long. Returns (ids, was_truncated)."""
        text, is_chat = self._render(built_prompt)
        # The chat template already contains the special tokens (e.g. BOS), so do not add them twice.
        token_ids = self.tokenizer(text, add_special_tokens=not is_chat)["input_ids"]
        limit = max(self.config.max_context - self.settings.max_new_tokens, 1)
        if len(token_ids) > limit:
            return token_ids[-limit:], True
        return token_ids, False

    def generate(self, built_prompts: Sequence[BuiltPrompt], first_ids: Sequence[int]) -> List[GenerationResult]:
        """Generate one answer for each prompt (one batch)."""
        from transformers import set_seed

        encoded = [self._encode(prompt) for prompt in built_prompts]
        padded = self.tokenizer.pad({"input_ids": [ids for ids, _ in encoded]}, return_tensors="pt", padding=True)
        input_ids = padded["input_ids"].to(self.input_device)
        attention_mask = padded["attention_mask"].to(self.input_device)

        generation_kwargs: Dict[str, object] = {
            "max_new_tokens": self.settings.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": self.settings.do_sample,
        }
        if self.settings.do_sample:
            generation_kwargs["temperature"] = self.settings.temperature
            generation_kwargs["top_p"] = self.settings.top_p
        else:
            # Some models ship sampling defaults in generation_config.json; clear them for greedy decoding.
            generation_kwargs.update({"temperature": None, "top_p": None, "top_k": None})

        set_seed(self.settings.seed + (min(first_ids) if first_ids else 0))
        with self.torch.no_grad():
            generated = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **generation_kwargs)

        results = []
        new_tokens = generated[:, input_ids.shape[1]:]
        for row_index, (_, was_truncated) in enumerate(encoded):
            row_tokens = new_tokens[row_index]
            num_new_tokens = int((row_tokens != self.tokenizer.pad_token_id).sum().item())
            text = self.tokenizer.decode(row_tokens, skip_special_tokens=True).strip()
            results.append(GenerationResult(text, num_new_tokens, was_truncated))
        return results

    def close(self) -> None:
        """Free GPU memory so the next model fits."""
        del self.model
        del self.tokenizer
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------- vLLM backend
class VLLMGenerator:
    """Generation with vLLM (Linux + CUDA). Untested on Windows; the HF backend is the fallback."""

    backend_name = "vllm"

    def __init__(self, config: ModelConfig, settings: GenerationSettings) -> None:
        from vllm import LLM, SamplingParams

        self.config = config
        self.settings = settings
        llm_kwargs: Dict[str, object] = {
            "model": config.model_id,
            "dtype": config.dtype,
            "max_model_len": config.max_context,
            "trust_remote_code": config.trust_remote_code,
            "seed": settings.seed,
        }
        self.llm = LLM(**llm_kwargs)
        prompt_limit = max(config.max_context - settings.max_new_tokens, 1)
        self.sampling_params = SamplingParams(
            temperature=settings.temperature if settings.do_sample else 0.0,
            top_p=settings.top_p if settings.do_sample else 1.0,
            max_tokens=settings.max_new_tokens,
            seed=settings.seed,
            truncate_prompt_tokens=prompt_limit,
        )

    def generate(self, built_prompts: Sequence[BuiltPrompt], first_ids: Sequence[int]) -> List[GenerationResult]:
        chat_prompts = [prompt for prompt in built_prompts if not isinstance(prompt, str)]
        outputs_by_position: Dict[int, object] = {}
        chat_positions = [i for i, prompt in enumerate(built_prompts) if not isinstance(prompt, str)]
        text_positions = [i for i, prompt in enumerate(built_prompts) if isinstance(prompt, str)]
        if chat_prompts:
            if self.config.supports_system_role == "false":
                chat_prompts = [merge_system_into_user(messages) for messages in chat_prompts]
            try:
                chat_outputs = self.llm.chat(chat_prompts, self.sampling_params, use_tqdm=False)
            except Exception:
                if self.config.supports_system_role != "auto":
                    raise
                chat_outputs = self.llm.chat(
                    [merge_system_into_user(messages) for messages in chat_prompts], self.sampling_params, use_tqdm=False
                )
            for position, output in zip(chat_positions, chat_outputs):
                outputs_by_position[position] = output
        if text_positions:
            text_outputs = self.llm.generate([built_prompts[i] for i in text_positions], self.sampling_params, use_tqdm=False)
            for position, output in zip(text_positions, text_outputs):
                outputs_by_position[position] = output
        results = []
        for position in range(len(built_prompts)):
            completion = outputs_by_position[position].outputs[0]
            results.append(GenerationResult(completion.text.strip(), len(completion.token_ids), False))
        return results

    def close(self) -> None:
        import torch

        del self.llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def create_generator(config: ModelConfig, settings: GenerationSettings, backend: str):
    """backend: 'auto' (vLLM if installed and usable, else HF), 'vllm' or 'hf'."""
    if backend in ("auto", "vllm"):
        vllm_possible = False
        try:
            import torch
            import vllm  # noqa: F401

            vllm_possible = torch.cuda.is_available() and config.quantization == "none"
        except ImportError:
            pass
        if vllm_possible:
            try:
                return VLLMGenerator(config, settings)
            except Exception as vllm_error:
                if backend == "vllm":
                    raise
                print(f"  vLLM could not load {config.name} ({vllm_error!r}); falling back to transformers.", flush=True)
        elif backend == "vllm":
            raise RuntimeError("vLLM is not installed, has no CUDA GPU, or quantization is on.")
    return HFGenerator(config, settings)


# ------------------------------------------------------------------------------------ resume logic
def result_path(results_dir: str, model_name: str, prompt_mode: str, task_id: str) -> str:
    return os.path.join(results_dir, model_name, prompt_mode, f"{task_id}.jsonl")


def read_done_ids(path: str, items_by_id: Dict[int, PromptItem]) -> Set[int]:
    """Ids already generated in a JSONL file. Raises if the stored prompt no longer matches the data."""
    done_ids: Set[int] = set()
    if not os.path.exists(path):
        return done_ids
    with open(path, encoding="utf-8") as jsonl_file:
        for line in jsonl_file:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a half-written last line from an interrupted run: regenerate it
            item = items_by_id.get(record["id"])
            if item is None:
                continue
            if record["prompt_sha1"] != prompt_hash(item.prompt):
                raise RuntimeError(f"{path}: prompt {record['id']} differs from the current data. Delete the file to restart it.")
            done_ids.add(record["id"])
    return done_ids


def run_model(
    config: ModelConfig,
    task_ids: List[str],
    prompt_modes: List[str],
    data_dir: str,
    results_dir: str,
    five_shot_prefix_path: str,
    settings: GenerationSettings,
    backend: str = "auto",
    max_prompts: int = 0,
    batch_size: Optional[int] = None,
) -> None:
    """Generate and save outputs for one model over all requested tasks and prompt modes."""
    five_shot_prefix = load_five_shot_prefix(five_shot_prefix_path)
    effective_batch_size = batch_size or config.batch_size
    tasks = [task for task in ALL_TASKS if task.task_id in task_ids]

    # Build the work list first, so the model is only loaded if something is missing.
    work: List[Tuple[Task, str, List[PromptItem], str]] = []
    for task in tasks:
        items = load_task_items(task, data_dir, max_prompts=max_prompts, seed=settings.seed)
        if items is None:
            print(f"  [skip] {task.task_id}: data file not found under {data_dir}", flush=True)
            continue
        items_by_id = {item.item_id: item for item in items}
        for prompt_mode in active_prompt_modes(task, prompt_modes):
            path = result_path(results_dir, config.name, prompt_mode, task.task_id)
            pending = [item for item in items if item.item_id not in read_done_ids(path, items_by_id)]
            if pending:
                work.append((task, prompt_mode, pending, path))
            else:
                print(f"  [done] {config.name}/{prompt_mode}/{task.task_id}", flush=True)
    if not work:
        return

    print(f"Loading {config.model_id} ...", flush=True)
    generator = create_generator(config, settings, backend)
    print(f"  backend: {generator.backend_name}", flush=True)
    try:
        for task, prompt_mode, pending, path in work:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print(f"  {config.name}/{prompt_mode}/{task.task_id}: {len(pending)} prompts to generate", flush=True)
            # Long prompts first: fewer wasted padding tokens, and out-of-memory errors show up early.
            pending = sorted(pending, key=lambda item: -len(item.prompt))
            with open(path, "a", encoding="utf-8") as jsonl_file:
                for start in range(0, len(pending), effective_batch_size):
                    batch = pending[start:start + effective_batch_size]
                    built_prompts = [
                        build_prompt(item.prompt, prompt_mode, config.use_chat_template, five_shot_prefix) for item in batch
                    ]
                    results = generator.generate(built_prompts, [item.item_id for item in batch])
                    for item, built_prompt, result in zip(batch, built_prompts, results):
                        record = {
                            "id": item.item_id,
                            "model": config.name,
                            "prompt_mode": prompt_mode,
                            "task": task.task_id,
                            "prompt": item.prompt,
                            "prompt_sha1": prompt_hash(item.prompt),
                            "reference": item.reference,
                            "input": built_prompt,
                            "output": result.output,
                            "num_new_tokens": result.num_new_tokens,
                            "prompt_truncated": result.prompt_truncated,
                        }
                        jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    jsonl_file.flush()
                    print(f"    {min(start + effective_batch_size, len(pending))}/{len(pending)}", flush=True)
    finally:
        generator.close()
        gc.collect()


def all_prompt_modes() -> List[str]:
    return list(PROMPT_MODES)
