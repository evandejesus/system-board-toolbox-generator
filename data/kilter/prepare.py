import os
import re
import pickle
import random
import numpy as np

# -------------------------------------------------
# paths
# -------------------------------------------------
input_file_path = os.path.join(os.path.dirname(__file__), "climbs.txt")
out_dir = os.path.dirname(__file__)

# -------------------------------------------------
# regex patterns
# -------------------------------------------------
COND_PATTERN = re.compile(r"<[^>]+>|\|CLIMB\|")
HOLD_PATTERN = re.compile(r"p\d+r(?:12|13|14|15)")

# -------------------------------------------------
# tokenize ONE climb (one line)
# -------------------------------------------------
def tokenize_line(line):
    tokens = []
    tokens += COND_PATTERN.findall(line)
    tokens += HOLD_PATTERN.findall(line)
    tokens.append("<END>")
    return tokens

# -------------------------------------------------
# read climbs as LINES (IMPORTANT)
# -------------------------------------------------
with open(input_file_path, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

print(f"total climbs: {len(lines):,}")

# -------------------------------------------------
# shuffle BEFORE splitting (CRITICAL FIX)
# -------------------------------------------------
random.seed(1337)
random.shuffle(lines)

# -------------------------------------------------
# split by CLIMB, not token
# -------------------------------------------------
split_idx = int(0.9 * len(lines))
train_lines = lines[:split_idx]
val_lines = lines[split_idx:]

print(f"train climbs: {len(train_lines):,}")
print(f"val climbs:   {len(val_lines):,}")

# -------------------------------------------------
# tokenize splits separately
# -------------------------------------------------
def tokenize_lines(lines):
    tokens = []
    for line in lines:
        toks = tokenize_line(line)
        if len(toks) < 3:  # sanity check (cond + hold + END)
            continue
        tokens.extend(toks)
    return tokens

train_tokens = tokenize_lines(train_lines)
val_tokens = tokenize_lines(val_lines)

print(f"train tokens: {len(train_tokens):,}")
print(f"val tokens:   {len(val_tokens):,}")

# -------------------------------------------------
# build vocabulary from BOTH splits
# -------------------------------------------------
vocab = sorted(set(train_tokens) | set(val_tokens))
vocab_size = len(vocab)
print(f"vocab size:   {vocab_size:,}")

stoi = {tok: i for i, tok in enumerate(vocab)}
itos = {i: tok for tok, i in stoi.items()}

def encode(tokens):
    return [stoi[t] for t in tokens]

# -------------------------------------------------
# encode
# -------------------------------------------------
train_ids = encode(train_tokens)
val_ids = encode(val_tokens)

# -------------------------------------------------
# save binaries
# -------------------------------------------------
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)

train_ids.tofile(os.path.join(out_dir, "train.bin"))
val_ids.tofile(os.path.join(out_dir, "val.bin"))

# -------------------------------------------------
# save meta
# -------------------------------------------------
meta = {
    "vocab_size": vocab_size,
    "stoi": stoi,
    "itos": itos,
}
with open(os.path.join(out_dir, "meta.pkl"), "wb") as f:
    pickle.dump(meta, f)

print("dataset preparation complete.")
