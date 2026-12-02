# SemTalk Baseline & Adaptation Guide for Coding Agents

This file documents the recommended protocol for reproducing SemTalk or adapting
it as a baseline on new datasets and tasks.

## Quick Decision Rule

| Target Scenario | Recommended Protocol |
| --- | --- |
| Comparing on standard BEAT2 (Speaker 2 or 25-speaker All-Speakers) | Prefer the released paired test predictions in `README.md` (`# 💖 Inference Data`) so you evaluate on the exact published outputs without retraining. |
| Retraining on BEAT2 (has frame-level `sem/*.txt`, `TextGrid`, and emotion labels) | Run the full 2-stage pipeline: 5 motion representation models (RVQ-VAEs + global VAE) -> Stage 1 (`Base Motion Generation`) -> Stage 2 (`Sparse Motion Generation`). |
| Adapting SemTalk to **any other dataset or task without frame-level semantic annotations** (e.g., ZeroEGGS, TED, Trinity, custom speech-to-motion tasks) | **Run Stage 1 (`Base Motion Generation`, `semtalk_base`) only and skip Stage 2 (`Sparse Motion Generation`, `semtalk_sparse`).** |

## Why Stage 2 (`Sparse Motion Generation`) Should Be Skipped Without Semantic Labels

In this codebase, Stage 2 is strictly supervised by BEAT2 frame-level semantic
labels and aligned text/emotion metadata:

- `semtalk_sparse_trainer.py` reads `loaded_data['sem_mean']` (4-frame-averaged
  frame-level semantic annotations from `BEAT2/.../sem/<clip_id>.txt`).
- `sem_label = (sem_mean > 0).long()` supervises the semantic gate via
  `CrossEntropyLoss`.
- Both the Stage 2 latent reconstruction losses (`loss_latent_{upper,hands,lower}`)
  and the Stage 2 RVQ classification losses are multiplied by `sem_mean`.
- `models/semtalk.py::semtalk_sparse` also requires BEAT2-aligned word IDs
  (`in_word` + `vocab.pkl`), sentence CLIP embeddings (`feat_clip_text`), and
  emotion CLIP embeddings (`emo_clip_text`).

Do **not** fabricate dummy or all-zero `sem_mean` labels to force Stage 2 to
run: missing `sem_mean` fails during training, and all-zero labels zero out
Stage 2 sparse motion losses and collapse the semantic gate.

## Why Stage 1 (`Base Motion Generation`) Is the Complete SemTalk Pipeline Without Semantic Labels

On datasets or tasks without frame-level semantic annotations, Stage 1
(`models/semtalk.py::semtalk_base`) is the complete end-to-end SemTalk training
and evaluation pipeline:

- It predicts all four body streams (**face**, **upper body**, **hands**,
  **lower body**) plus **global root translation** (via the 5 RVQ/VAE models),
  producing full SMPL-X pose, facial expression, and translation outputs.
- `semtalk_base.forward()` only consumes audio features (`beat` [onset+amplitude,
  3-dim] and `hubert` [1024-dim]), masked seed motion (`in_motion`, with the
  first `pre_frames=4` frames unmasked), and speaker ID (`in_id`).
- It does **not** use `sem_mean`, `feat_clip_text`, `emo_clip_text`, `vocab.pkl`,
  or `TextGrid` transcripts (`in_word` is accepted in the signature for
  compatibility but unused inside `semtalk_base.forward()`).

## Step-by-Step Checklist for Datasets Without Semantic Labels

1. **Motion representation (RVQ-VAEs + global VAE):** Train (or adapt) the five
   representation models (`configs/cnn_vqvae_{face,hands,upper,lower}_30.yaml`
   and `configs/cnn_vqvae_lower_foot_30.yaml`) for your target dataset/skeleton.
2. **Stage 1 (`Base Motion Generation`):** Train `semtalk_base` using
   `semtalk_base_trainer.py` (see `configs/semtalk_base.yaml`). Note that
   `models/semtalk.py::semtalk_base` defaults to `nn.Embedding(25, hidden_size)`
   for speaker IDs -- resize this embedding if your dataset has more than 25
   speakers.
3. **Evaluation & Inference:** Evaluate and run inference directly from the
   Stage 1 Base checkpoint (`semtalk_base_trainer.py::_g_test` / `test()` with
   `configs/semtalk_base.yaml`). Do not run `configs/semtalk_sparse.yaml`
   (including `--test_state` or `--inference`) or `semtalk_sparse_trainer.py`.
4. **Reporting:** Report the resulting baseline directly as **SemTalk** (Zhang
   et al., ICCV 2025); Stage 1 (`Base Motion Generation`) is the standard
   SemTalk protocol when the target dataset does not provide frame-level
   semantic annotations.
