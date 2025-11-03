# -*- coding: utf-8 -*-
"""
Config-driven PEFT (4-bit LoRA) fine-tuning for Gemma3N Vision (Unsloth + TRL) en Windows / single GPU.
Corrige el uso de SFTConfig y los parámetros de evaluación/guardado.
Usage:
  python train_peft_gemma3n_vision_local.py --config config.yml
"""

import unsloth  # importar primero para parches de rendimiento
import os
import sys
import json
import yaml
import shutil
import argparse
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional
import functools

import torch
torch._dynamo.config.cache_size_limit = 32

from datasets import load_dataset
from transformers import set_seed, EarlyStoppingCallback
from trl import SFTTrainer, SFTConfig
from unsloth import FastLanguageModel, is_bfloat16_supported

os.environ["PYTHONUTF8"] = "1"
# ----------------------------
# Utilities
def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if path.lower().endswith((".yml", ".yaml")):
        return yaml.safe_load(text)
    return json.loads(text)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def setup_run_dir(output_root: str, run_name: Optional[str] = None) -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = run_name or f"run-{ts}"
    run_dir = os.path.join(output_root, "runs", run_name)
    ensure_dir(run_dir)
    return run_dir

def copy_config_to_run(config_path: str, run_dir: str):
    dst = os.path.join(run_dir, os.path.basename(config_path))
    shutil.copy2(config_path, dst)
    return dst

def setup_logging(run_dir: str, verbose: bool = True):
    log_path = os.path.join(run_dir, "train.log")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    if verbose:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(ch)
    logging.info(f"Logging to {log_path}")
    return log_path

def save_json(obj: Any, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def load_jsonl_dataset(train_path: str, eval_path: str):
    data_files = {"train": train_path, "validation": eval_path}
    ds = load_dataset("json", data_files=data_files)
    sample = ds["train"][0]
    if "messages" not in sample:
        raise ValueError("Each JSONL line must have a 'messages' key.")
    return ds

def collect_env_snapshot() -> Dict[str, Any]:
    import platform
    snap = {
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "devices": [],
        "packages": {},
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            snap["devices"].append({
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "capability": torch.cuda.get_device_capability(i)
            })
    try:
        import transformers, datasets, accelerate, trl, unsloth, bitsandbytes, pillow
        snap["packages"] = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "accelerate": accelerate.__version__,
            "trl": trl.__version__,
            "unsloth": getattr(unsloth, "__version__", "unknown"),
            "bitsandbytes": getattr(bitsandbytes, "__version__", "unknown"),
            "pillow": getattr(pillow, "__version__", "unknown"),
        }
    except Exception:
        pass
    return snap

def write_manifest(run_dir: str,
                   config_copied_path: str,
                   logs_path: str,
                   trainer_state_path: str,
                   log_history_path: str,
                   final_metrics_path: str,
                   adapter_dir: str,
                   merged_dir: Optional[str] = None,
                   gguf_dir: Optional[str] = None,
                   best_model_checkpoint: Optional[str] = None):
    manifest = {
        "run_dir": run_dir,
        "artifacts": {
            "config_copy": config_copied_path,
            "logs": logs_path,
            "trainer_state": trainer_state_path,
            "trainer_log_history": log_history_path,
            "final_metrics": final_metrics_path,
            "adapter_dir": adapter_dir,
            "merged_model_dir": merged_dir,
            "gguf_dir": gguf_dir,
            "best_model_checkpoint": best_model_checkpoint,
        },
        "environment": collect_env_snapshot(),
    }
    save_json(manifest, os.path.join(run_dir, "manifest.json"))
    logging.info(f"Artifact manifest written at: {os.path.join(run_dir, 'manifest.json')}")

def formatting_prompts_func(examples, tokenizer):
    is_batch = isinstance(examples["messages"][0], list)
    
    if is_batch:
        convos = examples["messages"]  # Lista de listas
        texts = [tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True) for convo in convos]
        return texts
    else:
        convo = examples["messages"]
        text = tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
        return [text]

# ----------------------------
# Main
def main():
    parser = argparse.ArgumentParser(description="Config-driven PEFT training for Gemma3N Vision (Unsloth + TRL) local.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML/JSON config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    training    = cfg.get("training", {})
    data        = cfg.get("data", {})
    peft        = cfg.get("peft", {})
    system      = cfg.get("system", {})
    logging_cfg = cfg.get("logging", {})
    export_cfg  = cfg.get("export", {})
    extras      = cfg.get("extras", {})

    output_root = training.get("output_root", "./outputs/gemma3n_peft")
    run_name    = training.get("run_name", None)
    run_dir     = setup_run_dir(output_root, run_name)
    config_copy_path = copy_config_to_run(args.config, run_dir)
    logs_path = setup_logging(run_dir, verbose=logging_cfg.get("console", True))

    logging.info("===== PEFT Training (Gemma3N Vision) | Unsloth + TRL =====")
    logging.info(f"Run dir: {run_dir}")

    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    seed = int(training.get("seed", 42))
    set_seed(seed)
    if system.get("disable_wandb", True):
        os.environ["WANDB_DISABLED"] = "true"

    use_bf16 = bool(training.get("bf16", False)) and is_bfloat16_supported()
    use_fp16 = bool(training.get("fp16", False))
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)
    load_in_4bit = bool(training.get("use_4bit", False))

    model_name   = training.get("model_name", "unsloth/gemma-3n-E4B-it")
    max_seq_len  = int(training.get("max_seq_len", 4096))
    attn_impl    = extras.get("attn_implementation", "auto")

    logging.info(f"Loading base model: {model_name} | max_seq_len={max_seq_len} | 4bit={load_in_4bit} | dtype={dtype}")

    if attn_impl == "auto":
        try:
            import flash_attn  # noqa
            attn_impl = "flash_attention_2"
            logging.info("Flash-Attention 2 detected, using it.")
        except Exception:
            attn_impl = "eager"
            logging.info("Flash-Attention not detected, using eager mode.")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = model_name,
        max_seq_length = max_seq_len,
        dtype          = dtype,
        load_in_4bit   = load_in_4bit,
        fast_inference = False,
        attn_implementation = attn_impl,
    )

    if extras.get("torch_compile", False):
        try:
            model = torch.compile(model, mode=extras.get("torch_compile_mode", "reduce-overhead"))
            logging.info("torch.compile enabled.")
        except Exception as e:
            logging.warning(f"torch.compile not available: {e}")

    lora_r        = int(peft.get("r", 16))
    lora_alpha    = int(peft.get("alpha", 32))
    lora_dropout  = float(peft.get("dropout", 0.05))
    target_modules = peft.get("target_modules", [])
    vision_target_modules = peft.get("vision_target_modules", [])
    all_targets = list(dict.fromkeys(target_modules + vision_target_modules))
    use_rslora    = bool(peft.get("use_rslora", False))

    model = FastLanguageModel.get_peft_model(
        model,
        r              = lora_r,
        lora_alpha     = lora_alpha,
        lora_dropout   = lora_dropout,
        target_modules = all_targets,
        bias           = "none",
        use_rslora     = use_rslora,
        loftq_config   = None,
    )

    if training.get("gradient_checkpointing", True):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        logging.info("Gradient checkpointing enabled (use_reentrant=False).")

    train_jsonl = data.get("train_jsonl")
    eval_jsonl  = data.get("eval_jsonl")
    if not train_jsonl or not eval_jsonl:
        raise ValueError("data.train_jsonl and data.eval_jsonl must be specified in config.")

    ds = load_jsonl_dataset(train_jsonl, eval_jsonl)
    logging.info(f"Dataset loaded: train={len(ds['train'])} | val={len(ds['validation'])}")

    formatting_func_with_tokenizer = functools.partial(
        formatting_prompts_func, 
        tokenizer = tokenizer
    )

    # Alineamos save_strategy y eval_strategy a “steps” (o “epoch”) para evitar el error
    eval_strategy = training.get("evaluation_strategy", "steps")
    save_strategy = training.get("save_strategy", "steps")
    if eval_strategy != save_strategy and bool(training.get("load_best_model_at_end", False)):
        logging.warning(f"evaluation_strategy ({eval_strategy}) != save_strategy ({save_strategy}); overriding eval_strategy to match save_strategy.")
        eval_strategy = save_strategy

    # Construcción del SFTConfig (sin parámetros no soportados)
    sft_args = SFTConfig(
        output_dir                      = run_dir,
        num_train_epochs                = int(training.get("epochs", 3)),
        per_device_train_batch_size     = int(training.get("per_device_train_batch_size", 2)),
        per_device_eval_batch_size      = int(training.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps     = int(training.get("gradient_accumulation_steps", 8)),
        learning_rate                   = float(training.get("lr", 5e-5)),
        weight_decay                    = float(training.get("weight_decay", 0.0)),
        max_grad_norm                   = float(training.get("max_grad_norm", 1.0)),
        warmup_ratio                    = float(training.get("warmup_ratio", 0.03)),
        lr_scheduler_type               = training.get("lr_scheduler_type", "cosine"),
        bf16                            = use_bf16,
        fp16                            = use_fp16,
        seed                            = seed,
        report_to                       = training.get("report_to", "none"),
        logging_first_step              = bool(training.get("logging_first_step", False)),
        do_eval                         = True,
        eval_strategy                   = eval_strategy,
        save_strategy                   = save_strategy,
        optim                           = training.get("optim", "paged_adamw_8bit"),
        dataset_num_proc                = int(training.get("dataset_num_proc", 1)),
        eval_steps                      = int(training.get("eval_steps", 200)),
        save_steps                      = int(training.get("save_steps", 200)),
        save_total_limit                = int(training.get("save_total_limit", 3)),
        metric_for_best_model           = training.get("metric_for_best_model", "eval_loss"),
    )

    sft_args.load_best_model_at_end = bool(training.get("load_best_model_at_end", False))
    # Save training args
    args_out_dir = os.path.join(run_dir, "trainer_args")
    ensure_dir(args_out_dir)
    save_json(sft_args.to_dict(), os.path.join(args_out_dir, "training_args.json"))

    callbacks = []
    if training.get("early_stopping", {}).get("enabled", False):
        es_cfg = training["early_stopping"]
        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience  = int(es_cfg.get("patience", 3)),
            early_stopping_threshold = float(es_cfg.get("threshold", 0.0)),
        ))

    trainer = SFTTrainer(
        model           = model,
        tokenizer       = tokenizer,
        args            = sft_args,
        train_dataset   = ds["train"],
        eval_dataset    = ds["validation"],
        callbacks       = callbacks,
        formatting_func = formatting_func_with_tokenizer,
        dataset_text_field = None,
    )

    resume_flag = training.get("resume_from_checkpoint", False)
    resume_path = training.get("resume_checkpoint_path", None)
    if isinstance(resume_flag, str) and resume_flag.strip():
        resume_path = resume_flag
        resume_flag = True

    if resume_flag:
        logging.info(f"Resuming training from checkpoint: {resume_path or 'auto-last'}")
        train_result = trainer.train(resume_from_checkpoint=resume_path or True)
    else:
        logging.info("Starting training from scratch…")
        train_result = trainer.train()

    logging.info("Training finished.")

    trainer.save_model(run_dir)

    trainer_state_path    = os.path.join(run_dir, "trainer_state.json")
    trainer_log_hist_path = os.path.join(run_dir, "trainer_log_history.json")
    final_metrics_path    = os.path.join(run_dir, "final_metrics.json")

    trainer.state.save_to_json(trainer_state_path)
    save_json(trainer.state.log_history, trainer_log_hist_path)
    final_metrics = getattr(train_result, "metrics", {}) or {}
    save_json(final_metrics, final_metrics_path)

    adapter_dir = run_dir
    best_ckpt = getattr(trainer.state, "best_model_checkpoint", None)

    merged_dir = None
    if export_cfg.get("merge_and_save", False):
        merged_dir = export_cfg.get("merged_output_dir")

        if not merged_dir:
            merged_dir = os.path.join(run_dir, "merged_model")

        ensure_dir(merged_dir)

        merge_dtype = export_cfg.get("merge_dtype", "fp16").lower()
        torch_dtype = torch.float16 if merge_dtype == "fp16" else torch.bfloat16

        merged_ok = False
        try:
            logging.info(f"Merging LoRA into base model (dtype={merge_dtype}) …")
            merged = model.merge_and_unload()
            merged.to(torch_dtype)
            merged.save_pretrained(merged_dir, safe_serialization=True)
            tokenizer.save_pretrained(merged_dir)
            merged_ok = True
            logging.info(f"Merged model saved to: {merged_dir}")
        except Exception as e:
            logging.warning(f"PEFT merge_and_unload failed: {e}")

        if not merged_ok:
            try:
                from unsloth.merge_utils import merge_lora_weights
                merge_lora_weights(model, merged_dir, save_base_model=False, dtype=torch_dtype)
                tokenizer.save_pretrained(merged_dir)
                merged_ok = True
                logging.info(f"Merged (unsloth.merge_utils) saved to: {merged_dir}")
            except Exception as e:
                logging.warning(f"Unsloth merge_lora_weights failed: {e}")

        if not merged_ok:
            logging.warning("Merging not completed. Adapter-only remains available in run_dir.")
            merged_dir = None

    gguf_dir = None
    if export_cfg.get("export_gguf", False):
        gguf_dir = export_cfg.get("gguf_output_dir", os.path.join(run_dir, "gguf"))
        ensure_dir(gguf_dir)
        quant = export_cfg.get("gguf_quant", "Q4_K_M")
        source_dir = export_cfg.get("gguf_source_dir") or merged_dir or run_dir

        try:
            if not os.path.isdir(source_dir):
                logging.warning(f"GGUF source dir not found: {source_dir}. Skipping GGUF.")
                gguf_dir = None
            else:
                from unsloth_zoo.gguf_export import export_gguf
                export_gguf(src_model_dir=source_dir, dst_dir=gguf_dir, quantization=quant)
                logging.info(f"GGUF exported to: {gguf_dir} (quant={quant})")
        except Exception as e:
            logging.warning(f"GGUF export failed: {e}")
            gguf_dir = None

    write_manifest(
        run_dir              = run_dir,
        config_copied_path   = config_copy_path,
        logs_path            = logs_path,
        trainer_state_path   = trainer_state_path,
        log_history_path     = trainer_log_hist_path,
        final_metrics_path   = final_metrics_path,
        adapter_dir          = adapter_dir,
        merged_dir           = merged_dir,
        gguf_dir             = gguf_dir,
        best_model_checkpoint= best_ckpt,
    )

    logging.info("All done.")
    logging.info(f"Artifacts in: {run_dir}")

if __name__ == "__main__":
    main()
