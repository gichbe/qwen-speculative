#!/bin/zsh
set -e
cd ~/Downloads/qwen-speculative
S=.venv/bin/specdec
$S teacher --prompts data/prompts_train.jsonl --out data/completions_train.jsonl > runs/teacher_train_greedy.log 2>&1
$S teacher --prompts data/prompts_eval.jsonl --out data/completions_eval.jsonl > runs/teacher_eval_greedy.log 2>&1
$S train --data data/completions_train.jsonl --out runs/distilled_greedy --epochs 3 --batch-size 8 --grad-accum 2 --lr 2e-4 --rank 16 > runs/train_greedy.log 2>&1
$S evaluate --completions data/completions_dev.jsonl --ks 4 --out runs/dev_selection_greedy.json \
  --drafts original=original epoch1=runs/distilled_greedy/epoch1 epoch2=runs/distilled_greedy/epoch2 epoch3=runs/distilled_greedy/epoch3 > runs/dev_selection_greedy.log 2>&1
echo DONE
