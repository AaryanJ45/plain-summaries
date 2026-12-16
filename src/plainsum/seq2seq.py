"""Fine-tuning and generation for the encoder-decoder models (BART, Flan-T5).

The Colab notebooks and the local FastAPI app both import this module, so
training-time and serving-time preprocessing and decoding settings match.
"""
import math
import os

import torch

MAX_SOURCE_TOKENS = 1024
MAX_TARGET_TOKENS = 320  # journalist summaries average ~176 words

SYSTEMS = {
    "bart": {
        "base_model": "facebook/bart-large",
        "prefix": "",
        "lr": 3e-5,
        "epochs": 6,
        "batch_size": 1,  # bart-large in fp32 + Adam leaves a 15 GB T4 too little room for batch 2
        "grad_accum": 16,  # keeps the effective batch at 16
        "grad_checkpoint": True,  # recompute activations in backward: ~30% slower, far less GPU memory
    },
    "flan_t5": {
        "base_model": "google/flan-t5-base",
        "prefix": "Summarize this research for a general audience: ",
        "lr": 3e-4,
        "epochs": 8,
        "batch_size": 2,
        "grad_accum": 8,
    },
}

GENERATION_KWARGS = {
    "num_beams": 4,
    "max_new_tokens": MAX_TARGET_TOKENS,
    "min_new_tokens": 60,
    "length_penalty": 1.5,
    "no_repeat_ngram_size": 3,
    "early_stopping": True,
}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def tokenize_examples(tokenizer, examples: list, prefix: str) -> list:
    features = []
    for ex in examples:
        enc = tokenizer(prefix + ex["source"], max_length=MAX_SOURCE_TOKENS, truncation=True)
        enc["labels"] = tokenizer(text_target=ex["reference"], max_length=MAX_TARGET_TOKENS, truncation=True)["input_ids"]
        features.append(dict(enc))
    return features


def train(system: str, train_examples: list, dev_examples: list, output_dir: str, base_model: str = None,
          checkpoint_dir: str = None, **overrides):
    """Fine-tune one system and save the best checkpoint (by dev loss) to output_dir.

    Epoch checkpoints go to checkpoint_dir (point it at Google Drive on Colab). If it already holds
    one, training resumes from it, so a disconnected session loses at most one epoch.
    """
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments)

    cfg = {**SYSTEMS[system], **overrides}
    base_model = base_model or cfg["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    # transformers 5 loads in the checkpoint's dtype (bart-large ships fp16). Training pure-fp16
    # weights diverges (loss in the hundreds), so keep fp32 master weights; autocast does the mixed precision.
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model, dtype=torch.float32)

    if cfg.get("grad_checkpoint"):
        model.config.use_cache = False  # incompatible with checkpointing

    train_features = tokenize_examples(tokenizer, train_examples, cfg["prefix"])
    dev_features = tokenize_examples(tokenizer, dev_examples, cfg["prefix"])

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    # T5 overflows in fp16, so it trains in bf16 when the GPU has it and fp32 otherwise.
    fp16 = cuda and not bf16 and system == "bart"

    steps_per_epoch = math.ceil(len(train_features) / (cfg["batch_size"] * cfg["grad_accum"]))
    args = Seq2SeqTrainingArguments(
        output_dir=checkpoint_dir or output_dir + "/checkpoints",
        learning_rate=cfg["lr"],
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        warmup_steps=max(1, int(0.05 * steps_per_epoch * cfg["epochs"])),
        weight_decay=0.01,
        label_smoothing_factor=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        gradient_checkpointing=cfg.get("grad_checkpoint", False),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=fp16,
        bf16=bf16,
        report_to="none",
        seed=42,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_features,
        eval_dataset=dev_features,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
    )
    has_checkpoint = bool(checkpoint_dir) and os.path.isdir(checkpoint_dir) and any(
        d.startswith("checkpoint-") for d in os.listdir(checkpoint_dir))
    trainer.train(resume_from_checkpoint=True if has_checkpoint else None)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return trainer


def load(model_dir: str, device: str = None):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = device or pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
    return model, tokenizer


@torch.inference_mode()
def generate(model, tokenizer, sources: list, system: str, batch_size: int = 4) -> list:
    prefix = SYSTEMS[system]["prefix"]
    outputs = []
    for i in range(0, len(sources), batch_size):
        batch = [prefix + s for s in sources[i:i + batch_size]]
        enc = tokenizer(batch, max_length=MAX_SOURCE_TOKENS, truncation=True, padding=True, return_tensors="pt")
        enc = {k: v.to(model.device) for k, v in enc.items()}
        ids = model.generate(**enc, **GENERATION_KWARGS)
        outputs.extend(t.strip() for t in tokenizer.batch_decode(ids, skip_special_tokens=True))
    return outputs
