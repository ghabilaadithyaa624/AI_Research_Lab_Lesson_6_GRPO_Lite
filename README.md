# AI Research Lab — Lesson 6: Reinforcement Learning with Group-Relative Rewards (GRPO-Lite)

An educational, single-update policy-gradient RL implementation inspired by **GRPO (Group Relative Policy Optimization)** using deterministic verifiable arithmetic rewards. Built to run on a 6 GB VRAM laptop GPU (NVIDIA RTX 3050) starting from a trained DPO LoRA adapter (`results/dpo_adapter/`).

> **Scope note:** This is an educational GRPO-inspired single-update REINFORCE implementation (`KL beta = 0`, no stale-rollout PPO clipping). See [README_LESSON_6.md](README_LESSON_6.md) for the exact algorithmic boundaries.

## Key Features

- **On-Policy Group Sampling & Verifiable Rewards (`train_rl.py`, `rl_utils.py`)**:
  - Samples `group_size` (default 4) completions per arithmetic prompt (`temperature=1.0`, no top-k/top-p truncation).
  - Scores completions deterministically (`FINAL: <correct integer>` = `1.0`, bare correct integer = `0.80`, single embedded correct integer = `0.55`, valid format with wrong number = `0.20`, else `0.0`).
  - Normalizes advantages within each sampled group and skips updates when all group rewards are equal.
  - Saves the new adapter to `results/rl_adapter/` without overwriting `lora_adapter/` or `dpo_adapter/`.
- **Dataset Validation & Offline Unit Tests (`validate_rl_tasks.py`, `test_lesson6.py`)**: Audits 42 training and 18 validation arithmetic tasks and verifies reward scoring and group advantage math offline on CPU.
- **Sequential Evaluation (`evaluate_rl.py`)**: Greedily decodes the 18 held-out validation problems on both DPO and RL adapters one at a time, comparing mean verifiable reward, exact `FINAL:` format rate, and format-independent integer accuracy.

## Project Structure

```text
.
├── rl_utils.py            # Verifiable arithmetic reward & group advantage functions
├── rl_model_utils.py      # Model/adapter loading and generation helpers
├── validate_rl_tasks.py   # Audits rl_data/train.jsonl and rl_data/validation.jsonl
├── test_lesson6.py        # Offline CPU unit tests for rewards & data splits
├── train_rl.py            # On-policy group-relative RL training loop
├── evaluate_rl.py         # Sequential DPO vs. RL evaluation on held-out tasks
├── rl_data/
│   ├── train.jsonl        # 42 synthetic arithmetic problems
│   └── validation.jsonl   # 18 held-out synthetic arithmetic problems
├── README_LESSON_6.md     # Full Lesson 6 specification & analysis notes
└── .gitignore
```

## Setup & Usage

Copy these files into an existing Lesson 2–5 workspace that already contains `.venv/` and `results/dpo_adapter/`.

### 1. Audit Dataset & Run Offline Unit Tests

```powershell
.\.venv\Scripts\python.exe validate_rl_tasks.py
.\.venv\Scripts\python.exe test_lesson6.py
```

### 2. Train with On-Policy Group Rollouts

```powershell
.\.venv\Scripts\python.exe train_rl.py --steps 20 --group-size 4
```

For lower VRAM usage or saving to a separate trial folder:

```powershell
.\.venv\Scripts\python.exe train_rl.py --steps 10 --group-size 2 --max-new-tokens 12 --output-adapter results/rl_adapter_trial2
```

### 3. Evaluate Against the DPO Adapter

```powershell
.\.venv\Scripts\python.exe evaluate_rl.py
```

## References

- [DeepSeekMath / GRPO Paper (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [Hugging Face TRL GRPOTrainer Docs](https://huggingface.co/docs/trl/grpo_trainer)
