import os
import torch
import wandb
import argparse
from transformers import (AutoTokenizer, GemmaConfig, GemmaForCausalLM,
                          Trainer, TrainingArguments, DataCollatorForLanguageModeling)
from dataset import TextLineDataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_config_path", type=str, required=True)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--save_steps", type=int, default=5000)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    args = parser.parse_args()

    # Initialize wandb
    wandb.init(project="slm_pretrain", config=vars(args))

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    tokenizer.pad_token = tokenizer.eos_token  # ensure pad token set

    # Load or create model config
    config = GemmaConfig.from_pretrained(args.model_config_path) \
             if os.path.isdir(args.model_config_path) else GemmaConfig(**torch.load(args.model_config_path))
    # Ensure vocab size matches tokenizer
    config.vocab_size = len(tokenizer)
    model = GemmaForCausalLM(config)

    train_dataset = TextLineDataset(args.train_file, tokenizer, block_size=args.block_size)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        learning_rate=args.learning_rate,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        evaluation_strategy="steps",
        logging_steps=100,
        load_best_model_at_end=False,
        fp16=True,
        report_to=["wandb"],
        run_name="slm_pretrain_run1",
        # for multi-GPU you can set ddp accelerator
    )

    if args.resume_from_checkpoint:
        last_checkpoint = args.resume_from_checkpoint
    else:
        last_checkpoint = None

    trainer = Trainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        data_collator=data_collator
    )

    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    wandb.finish()

if __name__ == "__main__":
    main()
