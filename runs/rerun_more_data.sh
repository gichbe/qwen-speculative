#!/bin/zsh
set -e
cd ~/Downloads/qwen-speculative
S=.venv/bin/specdec
$S teacher --prompts data/prompts_train_extra.jsonl --out data/completions_train_extra.jsonl > runs/teacher_train_extra.log 2>&1
cat data/completions_train.jsonl data/completions_train_extra.jsonl > data/completions_train_8k.jsonl
$S train --data data/completions_train_8k.jsonl --out runs/distilled_8k_lr5e-5 --epochs 2 --batch-size 8 --grad-accum 2 --lr 5e-5 --rank 16 > runs/train_8k_lr5e-5.log 2>&1
$S evaluate --completions data/completions_dev.jsonl --ks 4 --out runs/dev_selection_8k.json \
  --drafts original=original epoch1=runs/distilled_8k_lr5e-5/epoch1 epoch2=runs/distilled_8k_lr5e-5/epoch2 > runs/dev_selection_8k.log 2>&1
echo DONE
