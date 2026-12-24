"""Continual pre-training (full fine-tuning) of Qwen2.5-0.5B on a built data mix.

The same code runs on the Mac (MPS, bf16) and on Kaggle (1-2 GPUs, fp16 on T4/P100):
  python scripts/cpt/train_cpt.py --config configs/cpt/main_ur75.yaml
  torchrun --nproc_per_node 2 scripts/cpt/train_cpt.py --config configs/cpt/main_ur75.yaml

Design (following Ibrahim et al. 2024, "Simple and Scalable Strategies to Continually Pre-train LLMs"):
- the LR is re-warmed to its peak and re-decayed with a cosine schedule to `min_lr_ratio` of peak;
- English replay comes from the mix itself (configs/data/mixes/), not from this script;
- the train loss, and validation loss/perplexity on Urdu and English held-out pools, are logged to
  <output_dir>/metrics.jsonl so the forgetting/adaptation trade-off can be plotted.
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
from transformers import (AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments,
                          default_data_collator)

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
        cfg[key] = yaml.safe_load(value)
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

    def __init__(self, path: str, tokens_per_step: int):
        self.path, self.tokens_per_step = path, tokens_per_step
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        rec = {"step": state.global_step, "tokens": state.global_step * self.tokens_per_step,
               "elapsed_s": round(time.time() - self.t0, 1), **logs}
        for k, v in list(logs.items()):
            if k.endswith("_loss") and isinstance(v, (int, float)) and v < 20:
                rec[k[:-5] + "_ppl"] = round(math.exp(v), 3)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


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
        weight_decay=cfg["weight_decay"],
        adam_beta1=cfg["adam_beta1"], adam_beta2=cfg["adam_beta2"], adam_epsilon=1e-8,
        max_grad_norm=cfg["max_grad_norm"],
        optim=cfg.get("optim", "adamw_torch"),
        bf16=hw["precision"] == "bf16",
        fp16=hw["precision"] == "fp16",
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg["gradient_checkpointing"] else None,
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        eval_on_start=cfg.get("eval_on_start", True),
        logging_steps=cfg["logging_steps"],
        save_strategy="steps",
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
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
        "resumed_from": resume,
    }
    if rank0:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "run_info.json"), "w") as f:
            json.dump(run_info, f, indent=1)
        print(json.dumps({k: run_info[k] for k in ("hardware", "world_size", "max_steps",
                                                   "gradient_accumulation_steps", "planned_tokens")}))

    trainer = Trainer(
        model=model, args=args,
        train_dataset=CausalLMBlocks(train_blocks), eval_dataset=eval_sets,
        data_collator=default_data_collator,
        callbacks=[MetricsLogger(os.path.join(output_dir, "metrics.jsonl"), tokens_per_step)],
    )
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    final_eval = trainer.evaluate()
    if rank0:
        trainer.save_model(os.path.join(output_dir, "final"))
        summary = {"train_runtime_s": round(time.time() - t0), "train_loss": result.training_loss,
                   "tokens_per_second": round(max_steps * tokens_per_step / (time.time() - t0)),
                   "final_eval": {k: v for k, v in final_eval.items() if k.endswith("_loss")},
                   "final_eval_ppl": {k[:-5] + "_ppl": round(math.exp(v), 3)
                                      for k, v in final_eval.items() if k.endswith("_loss")}}
        with open(os.path.join(output_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        return summary
    return {}
