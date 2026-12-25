"""Supervised fine-tuning (full fine-tuning) on the bilingual ChatML mix.

  python scripts/sft/train_sft.py --config configs/sft/cpt_sft.yaml
  torchrun --nproc_per_node 2 scripts/sft/train_sft.py --config configs/sft/cpt_sft.yaml

- Loss is on assistant replies only (plus their closing <|im_end|>), see urdu_llm.sft.data.encode_chat.
- Validation is reported separately for single-turn Urdu, single-turn English and multi-turn held-out
  examples, as token-weighted loss and
  bits per byte of the reply text. Bits per byte compares models with different tokenizers, which is
  what Experiment 2 needs (CPT->SFT uses the 8k-extended tokenizer, SFT-only uses Qwen's own).
- At the end the model is saved with <|im_end|> as a stop token, and replies to a fixed set of Urdu and
  English prompts are written to samples.json as a first qualitative check.
"""
import datetime as dt
import json
import math
import os
import platform
import time

import torch
import transformers
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig, Trainer,
                          TrainerCallback, TrainingArguments)

from urdu_llm.cpt.train import MetricsLogger, TimeBudget, git_commit
from urdu_llm.sft.data import PadCollator, SFTDataset, read_examples
from urdu_llm.utils.device import detect_precision

SAMPLE_PROMPTS = [
    ("ur", "qa", "پاکستان کا دارالحکومت کون سا شہر ہے اور یہ کب دارالحکومت بنا؟"),
    ("ur", "explain", "بارش کیسے ہوتی ہے؟ آسان الفاظ میں سمجھائیں۔"),
    ("ur", "translation", "اس جملے کا انگریزی میں ترجمہ کریں: 'علم حاصل کرنا ہر انسان کا حق ہے۔'"),
    ("ur", "summarization", "درج ذیل خبر کا مختصر خلاصہ لکھیں:\n\nلاہور میں شدید دھند کے باعث موٹر وے کو کئی گھنٹوں "
                            "کے لیے بند کر دیا گیا۔ حکام کے مطابق حد نگاہ پچاس میٹر سے بھی کم ہو گئی تھی۔ مسافروں کو "
                            "ہدایت کی گئی کہ وہ غیر ضروری سفر سے گریز کریں اور گاڑیوں کی فوگ لائٹس استعمال کریں۔"),
    ("en", "qa", "What is photosynthesis? Answer in two sentences."),
    ("en", "translation", "Translate into Urdu: 'The library opens at nine in the morning.'"),
    ("en", "instruction", "Give three tips for staying focused while studying."),
    ("en", "summarization", "Summarize in one sentence: The city council voted on Tuesday to expand the bus "
                            "network, adding four new routes that connect the suburbs to the university. "
                            "Officials said the routes will start in March and fares will not change."),
    # follow-ups: the earlier turns are given, the model writes the last reply
    ("ur", "follow_up", [{"role": "user", "content": "چائے صحت کے لیے کیسے فائدہ مند ہے؟"},
                         {"role": "assistant", "content": "چائے میں اینٹی آکسیڈنٹس ہوتے ہیں جو جسم کے خلیوں کو نقصان سے "
                                                          "بچاتے ہیں۔ یہ توجہ بڑھاتی ہے اور دل کی صحت کے لیے بھی مفید ہے۔"},
                         {"role": "user", "content": "یہی بات انگریزی میں بتائیں۔"}]),
    ("en", "follow_up", [{"role": "user", "content": "Name two benefits of regular exercise."},
                         {"role": "assistant", "content": "Regular exercise strengthens the heart and improves mood "
                                                          "by releasing endorphins."},
                         {"role": "user", "content": "Explain the second one in more detail."}]),
]


# --- evaluation -----------------------------------------------------------------------------

@torch.no_grad()
def evaluate_sets(model, eval_sets: dict, collator, precision: str, batch_size: int) -> dict:
    """Token-weighted reply loss and bits per byte for each held-out set (sharded across DDP ranks)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank, world = (torch.distributed.get_rank(), torch.distributed.get_world_size()) if dist else (0, 1)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    out = {}
    for name, ds in eval_sets.items():
        idx = list(range(rank, len(ds), world))
        nll = n_tok = n_bytes = 0.0               # Python floats (MPS has no float64)
        for s in range(0, len(idx), batch_size):
            items = [ds.items[i] for i in idx[s:s + batch_size]]
            batch = {k: v.to(device) for k, v in collator(items).items()}
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            labels = batch["labels"][:, 1:]
            logp = torch.nn.functional.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels,
                                                     ignore_index=-100, reduction="sum")
            nll += logp.item()
            n_tok += (labels != -100).sum().item()
            n_bytes += sum(it["target_bytes"] for it in items)
        if dist:
            t = torch.tensor([nll, n_tok, n_bytes], dtype=torch.float64, device=device)
            torch.distributed.all_reduce(t)
            nll, n_tok, n_bytes = t.tolist()
        loss = nll / n_tok
        out[f"eval_{name}_loss"] = round(loss, 5)
        out[f"eval_{name}_ppl"] = round(math.exp(loss), 3)
        out[f"eval_{name}_bpb"] = round(nll / math.log(2) / n_bytes, 5)
    if was_training:
        model.train()
    return out


class SFTEvalCallback(TrainerCallback):
    def __init__(self, eval_sets, collator, precision, batch_size, every, path):
        self.eval_sets, self.collator, self.precision = eval_sets, collator, precision
        self.batch_size, self.every, self.path = batch_size, every, path
        self.t0 = time.time()

    def run(self, model, step):
        m = evaluate_sets(model, self.eval_sets, self.collator, self.precision, self.batch_size)
        if int(os.environ.get("RANK", 0)) == 0:
            with open(self.path, "a") as f:
                f.write(json.dumps({"step": step, "elapsed_s": round(time.time() - self.t0, 1), **m}) + "\n")
            print(json.dumps({"step": step, **m}), flush=True)
        return m

    def on_train_begin(self, args, state, control, model=None, **kw):
        if state.global_step == 0:
            self.run(model, 0)

    def on_step_end(self, args, state, control, model=None, **kw):
        if self.every and state.global_step % self.every == 0 and state.global_step < state.max_steps:
            self.run(model, state.global_step)


@torch.no_grad()
def write_samples(model, tokenizer, system_prompt, path, max_new_tokens=200):
    model.eval()
    device = next(model.parameters()).device
    rows = []
    for lang, task, prompt in SAMPLE_PROMPTS:
        turns = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + turns
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1,
                             eos_token_id=[tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id],
                             pad_token_id=tokenizer.pad_token_id)
        reply = tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        rows.append({"lang": lang, "task": task, "prompt": prompt, "reply": reply})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    return rows


# --- main -----------------------------------------------------------------------------------

def train(cfg: dict, resume: str | None = None) -> dict:
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank0 = int(os.environ.get("RANK", 0)) == 0
    hw = detect_precision(cfg.get("precision"))
    output_dir = cfg["output_dir"]

    tok_src = cfg.get("tokenizer") or cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg.get("model_revision"),
                                                 dtype=torch.float32,
                                                 attn_implementation=cfg.get("attn_implementation", "sdpa"))
    model.config.use_cache = False
    if model.get_input_embeddings().weight.shape[0] < len(tokenizer):
        raise ValueError(f"model has {model.get_input_embeddings().weight.shape[0]} embedding rows but the "
                         f"tokenizer has {len(tokenizer)} tokens: pair the CPT model with its own tokenizer")

    mix_dir = os.path.join(cfg["data_dir"], cfg["mix"])
    system_prompt = cfg.get("system_prompt")
    train_rows = read_examples(os.path.join(mix_dir, "train.jsonl"))
    if cfg.get("max_train_examples"):
        train_rows = train_rows[:cfg["max_train_examples"]]
    val_rows = read_examples(os.path.join(mix_dir, "val.jsonl"))
    train_ds = SFTDataset(train_rows, tokenizer, system_prompt, cfg["max_len"])
    # single-turn Urdu, single-turn English, and all multi-turn conversations (incl. language switches)
    groups = {"val_ur": [r for r in val_rows if len(r["messages"]) == 2 and r["lang"] == "ur"],
              "val_en": [r for r in val_rows if len(r["messages"]) == 2 and r["lang"] == "en"],
              "val_multiturn": [r for r in val_rows if len(r["messages"]) > 2]}
    eval_sets = {name: SFTDataset(rows[:cfg.get("eval_examples")], tokenizer, system_prompt, cfg["max_len"])
                 for name, rows in groups.items() if rows}
    collator = PadCollator(tokenizer.pad_token_id)

    micro, global_bs = cfg["micro_batch_size"], cfg["global_batch_size"]
    if global_bs % (micro * world):
        raise ValueError(f"global_batch_size {global_bs} is not divisible by micro_batch_size x GPUs "
                         f"({micro} x {world})")
    accum = global_bs // (micro * world)
    steps_per_epoch = len(train_ds) // global_bs
    max_steps = cfg.get("max_steps") or round(steps_per_epoch * cfg["epochs"])
    eval_every = cfg.get("eval_steps") or max(1, steps_per_epoch // 2)

    args = TrainingArguments(
        output_dir=output_dir,
        max_steps=max_steps,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accum,
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": cfg["min_lr_ratio"]},
        warmup_steps=max(1, round(cfg["warmup_ratio"] * max_steps)),
        weight_decay=cfg["weight_decay"],
        adam_beta1=cfg["adam_beta1"], adam_beta2=cfg["adam_beta2"], adam_epsilon=1e-8,
        max_grad_norm=cfg["max_grad_norm"],
        optim=("adamw_torch_fused" if hw["device"] == "cuda" and cfg.get("optim", "adamw_torch") == "adamw_torch"
               else cfg.get("optim", "adamw_torch")),
        bf16=hw["precision"] == "bf16",
        fp16=hw["precision"] == "fp16",
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg["gradient_checkpointing"] else None,
        # batches of similar length waste little on padding; the longest batch runs first (OOM shows early)
        train_sampling_strategy="group_by_length",
        eval_strategy="no",                       # evaluation is SFTEvalCallback (token-weighted, per language)
        logging_steps=cfg["logging_steps"],
        save_strategy="steps" if cfg.get("save_checkpoints", True) else "no",
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        report_to="none",
        dataloader_num_workers=cfg.get("dataloader_num_workers", 2),
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )

    metrics_path = os.path.join(output_dir, "metrics.jsonl")
    run_info = {
        "started": dt.datetime.now().isoformat(timespec="seconds"), "config": cfg,
        "git_commit": git_commit(), "hardware": hw, "world_size": world,
        "gradient_accumulation_steps": accum, "max_steps": max_steps, "steps_per_epoch": steps_per_epoch,
        "eval_every": eval_every, "train_data": train_ds.totals(),
        "eval_data": {k: v.totals() for k, v in eval_sets.items()},
        "parameters": sum(p.numel() for p in model.parameters()), "tokenizer": tok_src,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
        "resumed_from": resume,
    }
    if rank0:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "run_info.json"), "w") as f:
            json.dump(run_info, f, indent=1)
        print(json.dumps({k: run_info[k] for k in ("hardware", "world_size", "max_steps", "steps_per_epoch",
                                                   "gradient_accumulation_steps", "train_data", "eval_data")}),
              flush=True)

    evaluator = SFTEvalCallback(eval_sets, collator, hw["precision"], cfg.get("eval_batch_size", micro),
                                eval_every, metrics_path)
    callbacks = [MetricsLogger(metrics_path, tokens_per_step=0), evaluator]
    budget = TimeBudget(cfg["max_hours"]) if cfg.get("max_hours") else None
    if budget:
        callbacks.append(budget)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=collator,
                      processing_class=tokenizer, callbacks=callbacks)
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

    final = evaluator.run(trainer.model, trainer.state.global_step)
    if not rank0:
        return {}
    model = trainer.model
    model.config.use_cache = True
    final_dir = os.path.join(output_dir, "final")
    if cfg.get("save_final", True):
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        model.generation_config = GenerationConfig(
            bos_token_id=tokenizer.eos_token_id, eos_token_id=[im_end, tokenizer.eos_token_id],
            pad_token_id=tokenizer.pad_token_id, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
            repetition_penalty=1.05, max_new_tokens=512)
        trainer.save_model(final_dir)
    samples = write_samples(model, tokenizer, system_prompt, os.path.join(output_dir, "samples.json")) \
        if cfg.get("write_samples", True) else []
    summary = {"train_runtime_s": round(time.time() - t0), "train_loss": result.training_loss,
               "steps": trainer.state.global_step, "epochs": round(trainer.state.global_step / steps_per_epoch, 2),
               "final_eval": final, "samples": len(samples)}
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary
