# train a miniature character-level shakespeare model
# good for debugging and playing on macbooks and such

out_dir = 'out-kilter'
eval_interval = 250 # keep frequent because we'll overfit
eval_iters = 200
log_interval = 10 # don't print too too often

# we expect to overfit on this small dataset, so only save when val improves
always_save_checkpoint = False

wandb_log = False # override via command line if you like
wandb_project = 'kilter'
wandb_run_name = 'mini-gpt'

dataset = 'kilter'
batch_size = 128
block_size = 64
gradient_accumulation_steps = 1

# baby GPT model :)
n_layer = 8
n_head = 8
n_embd = 512
dropout = 0.1

learning_rate = 3e-4 # with baby networks can afford to go a bit higher
max_iters = 5000
lr_decay_iters = 5000 # make equal to max_iters usually
min_lr = 3e-5 # learning_rate / 10 usually
beta2 = 0.99 # make a bit bigger because number of tokens per iter is small

warmup_iters = 200 # not super necessary potentially

# on macbook also add
# device = 'cpu'  # run on cpu only
# compile = False # do not torch compile the model
