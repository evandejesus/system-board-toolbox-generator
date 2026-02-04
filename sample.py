"""
Sample from a trained nanoGPT model (token-level, conditioned)
"""

import os
import pickle
import random
from contextlib import nullcontext

import torch
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# configuration
# -----------------------------------------------------------------------------
init_from = "resume"
out_dir = "out-kilter"

# ---- conditioning you want ----
GRADE = 24
ANGLE = 50
MATCH = False

num_samples = 10
max_new_tokens = 50          # hard cap, validator will shorten further
temperature = 0.9
top_k = 50
seed = 99011

device = "cuda"
dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"
compile = False
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device_type = "cuda" if "cuda" in device else "cpu"
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]

ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(
    device_type=device_type, dtype=ptdtype
)

# -----------------------------------------------------------------------------
# load model
# -----------------------------------------------------------------------------
ckpt_path = os.path.join(out_dir, "ckpt.pt")
checkpoint = torch.load(ckpt_path, map_location=device)

gptconf = GPTConfig(**checkpoint["model_args"])
model = GPT(gptconf)

state_dict = checkpoint["model"]
unwanted_prefix = "_orig_mod."
for k in list(state_dict.keys()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.eval()
model.to(device)

if compile:
    model = torch.compile(model)

# -----------------------------------------------------------------------------
# load tokenizer (meta.pkl)
# -----------------------------------------------------------------------------
meta_path = os.path.join("data", checkpoint["config"]["dataset"], "meta.pkl")
print(f"Loading meta from {meta_path}...")

with open(meta_path, "rb") as f:
    meta = pickle.load(f)

stoi = meta["stoi"]
itos = meta["itos"]

def encode(tokens):
    return [stoi[t] for t in tokens]

def decode(ids):
    return [itos[i] for i in ids]

# -----------------------------------------------------------------------------
# validation helpers
# -----------------------------------------------------------------------------
def truncate_at_finish(tokens):
    for i, t in enumerate(tokens):
        if t.endswith("r14"):  # finish
            return tokens[:i + 1]
    return tokens

def has_duplicate_holds(tokens):
    holds = [t.split("r")[0] for t in tokens if t.startswith("p")]
    return len(holds) != len(set(holds))

def is_valid_climb(tokens, min_len=5, max_len=20):
    holds = [t for t in tokens if t.startswith("p")]
    if not (min_len <= len(holds) <= max_len):
        return False

    roles = [t.split("r")[-1] for t in holds]

    # exactly one finish
    if roles.count("14") != 1:
        return False

    foot_count = roles.count("15")
    if not (3 <= foot_count):
        return False

    # 1–2 starts
    if not (1 <= roles.count("12") <= 2):
        return False

    # start must come before finish
    if roles.index("12") > roles.index("14"):
        return False

    # no duplicate holds
    if has_duplicate_holds(holds):
        return False

    return True

# -----------------------------------------------------------------------------
# build conditioning prompt
# -----------------------------------------------------------------------------
start_tokens = [
    f"<G={GRADE}>",
    f"<A={ANGLE}>",
    f"<M={MATCH}>",
    "|CLIMB|",
]

# safety check
for t in start_tokens:
    if t not in stoi:
        raise ValueError(f"Token {t} not in vocabulary")

start_ids = encode(start_tokens)
x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

# -----------------------------------------------------------------------------
# generate with rejection sampling
# -----------------------------------------------------------------------------
MAX_TRIES = 50

with torch.no_grad():
    with ctx:
        for _ in range(num_samples):
            for attempt in range(1, MAX_TRIES + 1):
                y = model.generate(
                    x,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                )

                tokens = decode(y[0].tolist())

                # drop conditioning prefix
                if "|CLIMB|" in tokens:
                    tokens = tokens[tokens.index("|CLIMB|") + 1 :]

                # stop at END or finish
                if "<END>" in tokens:
                    tokens = tokens[:tokens.index("<END>")]

                tokens = truncate_at_finish(tokens)

                if is_valid_climb(tokens):
                    print("".join(tokens))
                    print("---------------")
                    break

            else:
                print("FAILED TO GENERATE VALID CLIMB")
                print("---------------")
