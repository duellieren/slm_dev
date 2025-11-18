import os
from tokenizers import ByteLevelBPETokenizer
import argparse

def train_tokenizer(input_files, vocab_size=52000, min_frequency=2, special_tokens=None, out_dir="tokenizer_out"):
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(files=input_files,
                    vocab_size=vocab_size,
                    min_frequency=min_frequency,
                    special_tokens=special_tokens or ["<s>", "</s>", "<pad>", "<unk>", "<mask>"])
    os.makedirs(out_dir, exist_ok=True)
    tokenizer.save_model(out_dir, "tokenizer")
    print(f"Tokenizer saved to {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_files", nargs="+", required=True)
    parser.add_argument("--vocab_size", type=int, default=52000)
    parser.add_argument("--min_frequency", type=int, default=2)
    parser.add_argument("--out_dir", type=str, default="tokenizer_out")
    args = parser.parse_args()
    train_tokenizer(args.input_files, vocab_size=args.vocab_size,
                    min_frequency=args.min_frequency, out_dir=args.out_dir)
