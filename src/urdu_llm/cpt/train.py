"""Continual pre-training (full fine-tuning) of Qwen2.5-0.5B on a built data mix.

The same code runs on the Mac (MPS, bf16) and on Kaggle (1-2 GPUs, fp16 on T4/P100):
  python scripts/cpt/train_cpt.py --config configs/cpt/main_ur75.yaml
  torchrun --nproc_per_node 2 scripts/cpt/train_cpt.py --config configs/cpt/main_ur75.yaml

Design (following Ibrahim et al. 2024, "Simple and Scalable Strategies to Continually Pre-train LLMs"):
- the LR is re-warmed to its peak and re-decayed with a cosine schedule to `min_lr_ratio` of peak;
- English replay comes from the mix itself (configs/data/mixes/), not from this script;
- the train loss, and validation loss/perplexity/bits-per-byte on Urdu and English held-out pools,
  are logged to <output_dir>/metrics.jsonl so the forgetting/adaptation trade-off can be plotted.
  Bits per byte (bpb) is comparable across tokenizers; perplexity is not.

Vocabulary extension (configs/cpt/*_ur8k*.yaml): with `tokenizer:` set to the extended tokenizer, a
base model's embeddings are grown and mean-initialised (urdu_llm.cpt.vocab). Stage 1 sets
`train_only_new_embeddings: true` (only the new rows learn); stage 2 starts from stage 1's `final/`.
"""
import datetime as dt
import json
import math
import os
import platform
import subprocess
import time

import numpy as np
import torch
import transformers
import yaml
from huggingface_hub import hf_hub_download
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments, default_data_collator)

from urdu_llm.cpt.vocab import (bytes_per_predicted_token, extend_embeddings,
                                freeze_all_but_new_embeddings, load_tokenizer_json)

from urdu_llm.data.mix import MixedBlockDataset, PoolBlockDataset
from urdu_llm.utils.device import detect_precision


# --- config ---------------------------------------------------------------------------------

def load_config(path: str, overrides: list[str] = ()) -> dict:
    """YAML config with an optional `base:` file it inherits from, plus key=value overrides."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if base := cfg.pop("base", None):
        parent = load_config(os.path.join(os.path.dirname(path), base))
        parent.update(cfg)
        cfg = parent
    for item in overrides:
        key, value = item.split("=", 1)
        value = yaml.safe_load(value)
        if isinstance(value, str):                 # YAML 1.1 reads "1e-3" as a string
            try:
                value = float(value)
            except ValueError:
                pass
        cfg[key] = value
    return cfg


# --- data -----------------------------------------------------------------------------------

class CausalLMBlocks(torch.utils.data.Dataset):
    """Wraps a block dataset as HF causal-LM examples (labels = inputs; the model shifts them)."""

    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        x = torch.from_numpy(self.blocks[i])
        return {"input_ids": x, "labels": x}


# --- logging --------------------------------------------------------------------------------

class MetricsLogger(TrainerCallback):
    """Appends every log event to metrics.jsonl with tokens seen and perplexities added."""

    def __init__(self, path: str, tokens_per_step: int, bytes_per_token: dict | None = None):
        self.path, self.tokens_per_step = path, tokens_per_step
        self.bytes_per_token = bytes_per_token or {}
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        rec = {"step": state.global_step, "tokens": state.global_step * self.tokens_per_step,
               "elapsed_s": round(time.time() - self.t0, 1), **logs}
        for k, v in list(logs.items()):
            if k.endswith("_loss") and isinstance(v, (int, float)) and v < 20:
                rec[k[:-5] + "_ppl"] = round(math.exp(v), 3)
            name = k[len("eval_"):-len("_loss")] if k.startswith("eval_") and k.endswith("_loss") else None
            if name in self.bytes_per_token:
                rec[f"eval_{name}_bpb"] = round(v / math.log(2) / self.bytes_per_token[name], 5)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


class TimeBudget(TrainerCallback):
    """Stops cleanly (with a checkpoint) once `hours` have passed, e.g. before Kaggle's 12-hour limit.

    Rank 0's clock decides and is broadcast, so all DDP processes stop at the same step.
    The run is then continued with `--resume auto`.
    """

    def __init__(self, hours: float):
        self.limit, self.t0, self.stopped = hours * 3600, time.time(), False

    def on_step_end(self, args, state, control, **kwargs):
        flag = time.time() - self.t0 > self.limit
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            t = torch.tensor([int(flag)], device=args.device)
            torch.distributed.broadcast(t, src=0)
            flag = bool(t.item())
        if flag and state.global_step < state.max_steps:
            control.should_save = True
            control.should_training_stop = True
            self.stopped = True
        return control


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def last_checkpoint(output_dir: str) -> str | None:
    if not os.path.isdir(output_dir):
        return None
    ckpts = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    return os.path.join(output_dir, max(ckpts, key=lambda d: int(d.split("-")[1]))) if ckpts else None


# --- main -----------------------------------------------------------------------------------

def train(cfg: dict, resume: str | None = None) -> dict:
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank0 = int(os.environ.get("RANK", 0)) == 0
    hw = detect_precision(cfg.get("precision"))

    mix_dir = os.path.join(cfg["data_dir"], "mixes", cfg["mix"])
    pools_dir = os.path.join(cfg["data_dir"], "pools")
    train_blocks = MixedBlockDataset(mix_dir, pools_dir=pools_dir)
    seq_len = train_blocks.seq_len
    eval_sets = {name: CausalLMBlocks(PoolBlockDataset(pools_dir, name, seq_len, cfg["eval_blocks"]))
                 for name in cfg["eval_pools"]}

    micro, global_bs = cfg["micro_batch_size"], cfg["global_batch_size"]
    if global_bs % (micro * world):
        raise ValueError(f"global_batch_size {global_bs} is not divisible by micro_batch_size x GPUs "
                         f"({micro} x {world})")
    accum = global_bs // (micro * world)
    max_steps = cfg.get("max_steps") or len(train_blocks) // global_bs
    tokens_per_step = global_bs * seq_len
    output_dir = cfg["output_dir"]

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg.get("model_revision"), dtype=torch.float32,
        attn_implementation=cfg.get("attn_implementation", "sdpa"))
    model.config.use_cache = False

    # Tokenizer: the model's own, or an extended one (then grow + mean-initialise the embeddings).
    tok_src = cfg.get("tokenizer") or cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tok_json = load_tokenizer_json(tok_src if os.path.isdir(tok_src) else
                                   hf_hub_download(tok_src, "tokenizer.json", revision=cfg.get("model_revision")))
    vocab_info = None
    if cfg.get("tokenizer"):
        base_tok = load_tokenizer_json(hf_hub_download(cfg.get("base_tokenizer", "Qwen/Qwen2.5-0.5B"),
                                                       "tokenizer.json"))
        vocab_info = extend_embeddings(model, base_tok, tok_json)
    trainable = sum(p.numel() for p in model.parameters())
    if cfg.get("train_only_new_embeddings"):
        trainable = freeze_all_but_new_embeddings(model, model.config.urdu_vocab_extended_from)
    bytes_per_token = {name: bytes_per_predicted_token(pools_dir, name, seq_len, cfg["eval_blocks"], tok_json)
                       for name in cfg["eval_pools"]}

    args = TrainingArguments(
        output_dir=output_dir,
        max_steps=max_steps,
        per_device_train_batch_size=micro,
        per_device_eval_batch_size=cfg.get("eval_batch_size", micro),
        gradient_accumulation_steps=accum,
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": cfg["min_lr_ratio"]},
        warmup_steps=max(1, round(cfg["warmup_ratio"] * max_steps)),
        # no decay in the embeddings-only stage: AdamW's decoupled decay would shrink the frozen rows
        weight_decay=0.0 if cfg.get("train_only_new_embeddings") else cfg["weight_decay"],
        adam_beta1=cfg["adam_beta1"], adam_beta2=cfg["adam_beta2"], adam_epsilon=1e-8,
        max_grad_norm=cfg["max_grad_norm"],
        # Fused AdamW on CUDA: same update, no foreach temporaries the size of the model (T4 memory).
        optim=("adamw_torch_fused" if hw["device"] == "cuda" and cfg.get("optim", "adamw_torch") == "adamw_torch"
               else cfg.get("optim", "adamw_torch")),
        bf16=hw["precision"] == "bf16",
        fp16=hw["precision"] == "fp16",
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg["gradient_checkpointing"] else None,
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        eval_on_start=cfg.get("eval_on_start", True),
        logging_steps=cfg["logging_steps"],
        # probes (scripts/cpt/lr_probe.py) set save_checkpoints: false; HF otherwise saves at the last step
        save_strategy="steps" if cfg.get("save_checkpoints", True) else "no",
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        report_to="none",
        dataloader_num_workers=cfg.get("dataloader_num_workers", 2),
        dataloader_drop_last=True,
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        remove_unused_columns=False,
        prediction_loss_only=True,
        ddp_find_unused_parameters=False,
    )

    run_info = {
        "started": dt.datetime.now().isoformat(timespec="seconds"), "config": cfg,
        "git_commit": git_commit(), "hardware": hw, "world_size": world,
        "gradient_accumulation_steps": accum, "max_steps": max_steps,
        "tokens_per_step": tokens_per_step, "planned_tokens": max_steps * tokens_per_step,
        "mix_blocks": len(train_blocks), "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": trainable, "tokenizer": tok_src, "vocab_extension": vocab_info,
        "eval_bytes_per_token": bytes_per_token,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
        "resumed_from": resume,
    }
    if rank0:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "run_info.json"), "w") as f:
            json.dump(run_info, f, indent=1)
        print(json.dumps({k: run_info[k] for k in ("hardware", "world_size", "max_steps",
                                                   "gradient_accumulation_steps", "planned_tokens",
                                                   "trainable_parameters", "vocab_extension")}))

    callbacks = [MetricsLogger(os.path.join(output_dir, "metrics.jsonl"), tokens_per_step, bytes_per_token)]
    budget = TimeBudget(cfg["max_hours"]) if cfg.get("max_hours") else None
    if budget:
        callbacks.append(budget)
    trainer = Trainer(
        model=model, args=args,
        train_dataset=CausalLMBlocks(train_blocks), eval_dataset=eval_sets,
        data_collator=default_data_collator, processing_class=tokenizer,
        callbacks=callbacks,
    )
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    if budget and budget.stopped:
        partial = {"partial": True, "stopped_at_step": trainer.state.global_step, "max_steps": max_steps,
                   "reason": f"max_hours={cfg['max_hours']} reached; continue with --resume auto"}
        if rank0:
            with open(os.path.join(output_dir, "summary.json"), "w") as f:
                json.dump(partial, f, indent=1)
            print(json.dumps(partial))
        return partial
    final_eval = trainer.evaluate()
    if rank0:
        if cfg.get("save_final", True):
            trainer.save_model(os.path.join(output_dir, "final"))
        summary = {"train_runtime_s": round(time.time() - t0), "train_loss": result.training_loss,
                   # only the steps run in this session (a resumed run starts mid-way)
                   "tokens_per_second": round((max_steps - (int(resume.rsplit("-", 1)[-1]) if resume else 0))
                                              * tokens_per_step / (time.time() - t0)),
                   "final_eval": {k: v for k, v in final_eval.items() if k.endswith("_loss")},
                   "final_eval_ppl": {k[:-5] + "_ppl": round(math.exp(v), 3)
                                      for k, v in final_eval.items() if k.endswith("_loss")},
                   "final_eval_bpb": {f"eval_{n}_bpb": round(final_eval[f"eval_{n}_loss"] / math.log(2) / b, 5)
                                      for n, b in bytes_per_token.items() if f"eval_{n}_loss" in final_eval}}
        with open(os.path.join(output_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        return summary
    return {}
