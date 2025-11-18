import os
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast

class TextLineDataset(Dataset):
    def __init__(self, file_path, tokenizer: PreTrainedTokenizerFast, block_size=1024):
        with open(file_path, encoding="utf-8") as f:
            lines = [l.strip() for l in f if len(l.strip())>0]
        self.examples = tokenizer(lines, return_tensors="pt",
                                  truncation=True, padding="max_length",
                                  max_length=block_size)["input_ids"]
    def __len__(self):
        return len(self.examples)
    def __getitem__(self, i):
        input_ids = self.examples[i]
        return {"input_ids": input_ids, "labels": input_ids.clone()}
