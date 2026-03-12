"""
Model Customisation for Local Ollama Inference (Mac CPU)
=========================================================

Why not LoRA fine-tuning on a Mac CPU?
  - Llama 3 70B has ~70 billion parameters.
  - LoRA training requires loading the base model weights in bfloat16/float16
    plus gradient tensors – typically 160+ GB VRAM even at 4-bit.
  - Mac CPUs have no VRAM and backpropagation through 70B layers on CPU
    would take weeks per epoch.
  - bitsandbytes (used for QLoRA) is not supported on macOS CPU.

Practical alternative: Ollama Modelfile
  Ollama lets you customise model behaviour – system prompt, temperature,
  context length – via a plain-text Modelfile.  This gives you a "tailored"
  model variant without any training, and is the recommended local approach.

  For genuine embedding fine-tuning (retrieval improvement), the workflow is:
    1. Run the evaluation script to get baseline metrics.
    2. Export fine-tuning data (train_triplets.jsonl) created by
       prepare_finetune_dataset.py.
    3. Fine-tune on a cloud GPU (Google Colab, RunPod, Modal, etc.) using the
       LoRA script below, then export the GGUF.
    4. Import the GGUF into Ollama with a Modelfile.
    5. Re-run evaluate_retrieval.py --model finetuned to measure improvement.

────────────────────────────────────────────────────────────────────────────
STEP 1 – Create a product-search Modelfile (no training required)
────────────────────────────────────────────────────────────────────────────

  cat > Modelfile << 'EOF'
  FROM llama3:70b

  SYSTEM '''
  You are a product-search embedding model.  When given text, represent it
  as a dense semantic vector suitable for e-commerce retrieval.
  Focus on: product name, brand, material, use-case, and category.
  '''

  PARAMETER temperature 0
  PARAMETER num_ctx     2048
  EOF

  ollama create llama3-product-search -f Modelfile
  ollama run   llama3-product-search   # verify it works

  # Use the custom model for embeddings:
  OLLAMA_MODEL=llama3-product-search python ../data-pipeline/pipeline.py
  OLLAMA_MODEL=llama3-product-search python evaluate_retrieval.py --model finetuned

────────────────────────────────────────────────────────────────────────────
STEP 2 – (Optional) Cloud LoRA fine-tuning + GGUF import
────────────────────────────────────────────────────────────────────────────

  Run the code below on a cloud instance with ≥ 2× A100 80 GB GPUs,
  then convert and import the merged model as shown at the end.
"""

# ---------------------------------------------------------------------------
# Cloud LoRA fine-tuning script (not runnable on Mac CPU)
# ---------------------------------------------------------------------------

import os
import json
from pathlib import Path

SFT_DATA_FILE = "sft_train.jsonl"
OUTPUT_DIR    = "./lora_checkpoints"
MODEL_NAME    = os.getenv("MODEL_NAME", "meta-llama/Meta-Llama-3-8B-Instruct")
HF_TOKEN      = os.getenv("HF_API_TOKEN", "")


def train():
    """
    LoRA SFT training – run on a cloud GPU instance, not on a Mac CPU.

    Requirements:
      pip install transformers peft trl bitsandbytes accelerate datasets torch
      HF_API_TOKEN=<token> MODEL_NAME=meta-llama/Meta-Llama-3-70B-Instruct python fine_tune_lora.py
    """
    import torch
    from datasets import Dataset
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM, TrainingArguments, BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN, use_fast=True)
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        token=HF_TOKEN,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        bias="none", task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    records = [json.loads(l) for l in Path(SFT_DATA_FILE).read_text().splitlines() if l]
    texts   = [r["prompt"] + r["completion"] for r in records]
    dataset = Dataset.from_dict({"text": texts}).train_test_split(test_size=0.05, seed=42)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR, num_train_epochs=2,
        per_device_train_batch_size=2, gradient_accumulation_steps=8,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05,
        bf16=True, logging_steps=10, save_steps=100,
        evaluation_strategy="steps", eval_steps=100,
        load_best_model_at_end=True, report_to="none",
    )

    trainer = SFTTrainer(
        model=model, args=training_args,
        train_dataset=dataset["train"], eval_dataset=dataset["test"],
        tokenizer=tokenizer, dataset_text_field="text",
        max_seq_length=512, packing=True,
    )
    trainer.train()
    trainer.model.save_pretrained(OUTPUT_DIR + "/final")
    tokenizer.save_pretrained(OUTPUT_DIR + "/final")
    print(f"LoRA adapters saved to {OUTPUT_DIR}/final")


def merge_and_export():
    """
    Merge LoRA adapters → full model → convert to GGUF → import into Ollama.

    Run after train() on the cloud instance, then copy the .gguf to your Mac.
    """
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    print("Merging LoRA adapters ...")
    model     = AutoPeftModelForCausalLM.from_pretrained(OUTPUT_DIR + "/final")
    merged    = model.merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR + "/final")

    merged_path = OUTPUT_DIR + "/merged"
    merged.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)
    print(f"Merged model saved to {merged_path}")

    print("\nNext steps to use on your Mac:")
    print("  1. Convert to GGUF (on the cloud instance):")
    print("       python llama.cpp/convert_hf_to_gguf.py", merged_path, "--outfile llama3-product-search-q4.gguf")
    print("  2. Copy the .gguf to your Mac.")
    print("  3. Create a Modelfile:")
    print("       echo 'FROM ./llama3-product-search-q4.gguf' > Modelfile")
    print("  4. Import into Ollama:")
    print("       ollama create llama3-product-search -f Modelfile")
    print("  5. Update .env:  OLLAMA_MODEL=llama3-product-search")
    print("  6. Re-run the pipeline to re-embed products with the fine-tuned model.")
    print("  7. Evaluate:  python evaluate_retrieval.py --model finetuned")


if __name__ == "__main__":
    import sys
    if "--merge" in sys.argv:
        merge_and_export()
    else:
        train()
