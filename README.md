# system-board-toolbox-generator
system board llm practice

# Prerequisites
you need the `kilter.db` sqlite file from https://github.com/lemeryfertitta/BoardLib locally in `boardlib/kilter.db`

# Development
```
python3 -m venv venv
source venv/bin/activate
python build-dataset.py
python data/kilter/prepare.py

on a computer with a GPU:
python train.py config/train-kilter.py
python sample.py --out-dir=out-kilter