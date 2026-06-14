# Knowledge.md — `Train-from-scratch` (ViM Classifier huấn luyện từ đầu)

---

## 1. Tổng quan folder

- **Nhiệm vụ:** Train một **classifier Vision Mamba (ViM) 3D từ đầu (random init)** cho bài toán
  **phân loại KL grade (0–4)**. **KHÔNG** dùng pretrained encoder, **KHÔNG** có MAE/MiM/masking.
  Đây là **Task 1 / baseline đối chứng**: cho biết model ViM học được bao nhiêu khi **không** có Stage 1 pretraining.
- **Thuộc stage:** train-from-scratch (độc lập với Stage 1 và Stage 2 fine-tuning).
- **Input chính:** volume `(B, 1, 120, 160, 160)` + label KL. Data thật `.npz` hoặc synthetic có label.
- **Output chính:** `output/<run>/` gồm `args.json`, `vim3d_setup.json`, `vim3d_log.csv`,
  `val_metrics_{latest,best}.json`, `test_metrics.json`, `latest.pt`, `best.pt`, `epoch_NNNN.pt`.
- **Khi nào dùng:** làm **baseline so sánh** với Stage 2 fine-tuning (MAE_finetune). Có thể chạy bất cứ lúc nào,
  không phụ thuộc Stage 1.
- **Liên hệ 2 folder kia:**
  - ↔ `MAE_finetune`: **cùng** dạng classifier ViM + mean pool + head + FocalLoss + metric, **nhưng**:
    Train-from-scratch = **random init** (encoder_dim=192 Tiny, depth=12); MAE_finetune = **load
    `encoder_best.pt`** (encoder_dim=384, depth=8). Đừng nhầm: đây KHÔNG phải fine-tuning từ pretrained.
  - ↔ `MAE_pretrain-finetune`: không dùng chung runtime; `vim3d.py` ở đây là **nguồn 3D reference** mà Stage 1
    `vim3d_true_encoder.py` đã adapt (PatchEmbed3D, pos_embed sinusoidal, ý tưởng bidirectional block).

---

## 2. Cấu trúc thư mục và vai trò từng file

| File                             | Dùng để làm gì                                                                                                            | Được gọi bởi                | Gọi đến              | Bước |
|----------------------------------|---------------------------------------------------------------------------------------------------------------------------|-----------------------------|----------------------|------|
| `src/models/vim3d.py`            | `PatchEmbed3D`, `build_3d_sinusoidal_pos_embed`, `DebugFallbackBidirSSM`, `_build_ssm_mixer`, `DropPath`, `BidirVimBlock` | `vim3d_classifier.py`       | torch, (mamba_ssm)   | Building block ViM |
| `src/models/vim3d_classifier.py` | `VisionMamba3DClassifier`, `build_vim3d_classifier`                                                                       | `train_vim3d_classifier.py` | `vim3d.py`           | Model   |
| `src/data/mri_dataset.py`        | `MRINumpyDataset`, `SyntheticMRIDataset` (label), `build_mri_dataloader`                                                  | `train_vim3d_classifier.py` | numpy, torch, pandas | Data |
|`src/losses/clasification_loss.py`| `FocalLoss`, `build_criterion`, `compute_class_weights`                                                                   | `train_vim3d_classifier.py` | torch, numpy         | Loss (tách module — 2026-06-01) |
| `src/engine/train_engine.py`     | AMP helpers, `make_optimizer`/`make_scheduler`, `count_trainable_parameters`, `train_one_epoch`, `evaluate`, `append_log`,`save_json`, `save_checkpoint`| `train_vim3d_classifier.py` | sklearn, torch, tqdm | Engine (tách module )|
| `src/train_vim3d_classifier.py`  | **Entry point mỏng**: CLI + `set_seed`/`seed_worker`/`resolve_device`/`build_loader` + `main` orchestrate (import loss + engine) | launcher /người dùng | classifier, dataset, **losses**, **engine** | Orchestrator |
| `experiments/train_vim3d_scratch.ps1` | Launcher `-Mode dry/smoke/full`, `-Synthetic`                                                                        | người dùng                  | `python -m src.train_vim3d_classifier` | Chạy |
| `requirements.txt`               | Dependencies (torch, sklearn, mamba-ssm CUDA-only) | — | — | Setup |
| `ViM scratch.png`                | Diagram kiến trúc | — | — | Doc |

**Output conventions** (`output/<run>/`): `args.json`, `vim3d_setup.json` (model_config + encoder_backend +
class_weights + sample counts), `vim3d_log.csv`, `val_metrics_{latest,best}.json`, `test_metrics.json`,
`latest.pt`, `best.pt`, `epoch_NNNN.pt` (nếu `--save-every>0`).

---

## 3. Giải thích chi tiết từng module / class / function

### 3.1 `vim3d.py`
- **`_triple(value)`** — int → `(v,v,v)`.
- **`PatchEmbed3D(volume_size, patch_size, in_channels, embed_dim)`** — `Conv3d(kernel=stride=patch)`,
  output `(B, N, embed_dim)`; lưu `grid_size`, `num_patches`.
- **`build_3d_sinusoidal_pos_embed(embed_dim, grid_size)`** — sinusoidal 3D factorized (D,H,W); yêu cầu
  `embed_dim % 6 == 0` (192 và 384 đều hợp lệ); xử lý phần dư cho trục W; trả `(1, N, embed_dim)`.
- **`DebugFallbackBidirSSM(dim, kernel=5)`** — Conv1d fallback, **KHÔNG phải Mamba thật**; in WARNING mỗi forward.
- **`_build_ssm_mixer(dim, backend, *, allow_debug_fallback=False)`** — tạo 1 SSM mixer + trả `(module, backend_resolved)`:
  - `backend="fallback"` → cần `allow_debug_fallback=True`, ngược lại RuntimeError.
  - `backend ∈ {auto, mamba_ssm}` → thử `from mamba_ssm import Mamba`; nếu được trả `Mamba(d_model=dim,d_state=16,d_conv=4,expand=2)`;
    nếu lỗi và không cho fallback → **RuntimeError**; nếu cho fallback → warn + DebugFallback.
- **`DropPath(drop_prob)`** — stochastic depth.
- **`BidirVimBlock(dim, backend="auto", drop_path=0, allow_debug_fallback=False)`** — block ViM 2 chiều:
  `norm` LayerNorm, `ssm_fwd`/`ssm_bwd` từ `_build_ssm_mixer`, `drop_path`. `forward(x)` =
  `residual + drop_path(ssm_fwd(norm(x)) + ssm_bwd(flip(norm(x))).flip)`. (Khác Stage 1 `TrueBidirVimBlock3D`
  về **file/implementation** nhưng cùng cấu trúc key `norm/ssm_fwd/ssm_bwd`.)

### 3.2 `vim3d_classifier.py` — `VisionMamba3DClassifier`
- **Constructor:** `volume_size=(120,160,160), patch_size=(12,16,16), in_channels=1, num_classes=5,
  encoder_dim=192 (Tiny; Small=384), encoder_depth=12, head_dropout=0.2, drop_path_rate=0.1,
  mamba_backend="auto", allow_debug_fallback=False, pool="mean"`.
- Thành phần: `patch_embed`, `pos_embed` (buffer sinusoidal), `encoder_blocks` (ModuleList `BidirVimBlock`,
  drop_path ramp tuyến tính theo depth), `encoder_backend` (lấy từ block[0]), `encoder_norm` (LayerNorm),
  `head` (`LayerNorm → Dropout → Linear(encoder_dim, num_classes)`).
- **`initialize_weights()`** — Linear trunc_normal(0.02), LayerNorm (1,0), Conv kaiming.
- **`forward_features(volume)`** — `patch_embed + pos_embed` → blocks → `encoder_norm` → **mean/max pool** → `(B,E)`.
- **`forward(volume)`** — `head(forward_features)` → logits `(B, num_classes)`.
- **`encoder_parameters()` / `head_parameters()`** — 2 nhóm cho optimizer.
- **`build_vim3d_classifier(**kwargs)`** — factory.

### 3.3 `mri_dataset.py`
- **`MRINumpyDataset`** — như Stage 1/Stage 2 (npz `data`, normalize, resize trilinear, augment light, `return_label`).
- **`SyntheticMRIDataset(num_samples, volume_size, num_classes=5, seed=0)`** — **luôn** trả `(volume, label=index%num_classes)`
  (khác bản Stage 1 mặc định chỉ volume). Cho smoke test có nhãn.
- **`build_mri_dataloader(...)`** — factory (return_label=False ở đây; train script tự build loader có label).

### 3.4 `losses/classification_loss.py` (tách module — 2026-06-01)
- **`FocalLoss(gamma=1.2, weight=None)`** — focal loss cho class imbalance. `forward(logits, targets)`:
  `-(1-pt)^gamma * log_pt`, nhân `weight[targets]` nếu có, `.mean()`.
- **`compute_class_weights(dataset, num_classes, device)`** — inverse-frequency từ `dataset.df[label_column]`;
  Synthetic / không có `df` → trọng số đều (smoke). *(Bản refactor dùng `getattr(df)` thay cho `isinstance`
  — hành vi giống hệt cho 2 dataset class, tránh import data vào loss.)*
- **`build_criterion(args, class_weights)`** — `--loss ce` → CrossEntropy(label_smoothing); mặc định FocalLoss.

### 3.5 `engine/train_engine.py` (tách module — 2026-06-01)
- **`amp_context` / `make_grad_scaler`** — torch.amp + fallback API cũ → không FutureWarning (CPU = no-op).
- **`make_optimizer`** — AdamW 2-group (enc 3e-4 / head 1e-3 mặc định); **`make_scheduler`** — OneCycleLR
  (max_lr list, pct_start 0.1, div 10, final_div 100); **`count_trainable_parameters`**.
- **`train_one_epoch`** — grad accum + clip + AMP, scheduler step (skip nếu AMP overflow); trả `(train_loss, train_acc, global_step)`.
- **`evaluate`** — no_grad; đủ metric: accuracy, balanced_accuracy, macro_f1, weighted_f1, quadratic_kappa,
  confusion_matrix, classification_report, macro_roc_auc_ovr (ROC-AUC bọc try/except → None).
- **`append_log` / `save_json` / `save_checkpoint`** — CSV log, JSON atomic, checkpoint
  (model+optim+sched+scaler+args+model_config+best_score+global_step).

### 3.6 `train_vim3d_classifier.py` (entry point — orchestrator mỏng)
- **CLI chính:** `--data-root` (mặc định `../../SAG_3D_DESS_v1`), `--train/val/test-csv`, `--output-dir`
  (`output/vim3d_scratch`), `--volume-size/--patch-size`, `--encoder-dim 192`, `--encoder-depth 12`,
  `--head-dropout 0.2`, `--drop-path-rate 0.1`, `--pool`, `--num-classes 5`, `--mamba-backend {auto,mamba_ssm,fallback}`,
  `--epochs 100`, `--batch-size 2`, `--encoder-lr 3e-4`, `--head-lr 1e-3` (**cao hơn fine-tune** vì train scratch),
  `--weight-decay 0.05`, `--grad-accum-steps`, `--clip-grad`, `--loss {focal,ce}`, `--focal-gamma 1.2`,
  `--class-weights {balanced,none}`, `--label-smoothing`, `--normalization`, `--augment`, `--limit-samples`,
  `--amp`, `--device`, `--seed`, `--save-every`, `--dry-run`, `--synthetic`, `--allow-debug-fallback`.
- **`--synthetic` ⇒ tự bật `allow_debug_fallback`** (không cần data thật / mamba_ssm).
- **Chỉ còn tự định nghĩa:** `parse_args`, `set_seed`, `seed_worker`, `resolve_device`, `build_loader`, `main`.
  Loss **import** từ `src.losses.classification_loss`; engine **import** từ `src.engine.train_engine`
  (KHÔNG còn định nghĩa `FocalLoss`/`train_one_epoch`/`evaluate`/optimizer/checkpoint inline).
- **Luồng `main`:** build 3 loader (train/val/test) → build classifier (random init) → criterion + optimizer +
  scheduler + scaler → nếu `--dry-run`: 1 forward in shape rồi thoát → vòng epoch: train → evaluate(val) → ghi
  `vim3d_log.csv` → lưu latest + best (theo `val_macro_f1`) + epoch → cuối: load `best.pt` → evaluate(test) → `test_metrics.json`.
- **CSV `vim3d_log.csv`:** `epoch, train_loss, train_accuracy, val_loss, val_accuracy, val_balanced_accuracy,
  val_macro_f1, val_weighted_f1, val_quadratic_kappa, encoder_lr, head_lr, seconds, global_step`.

### 3.7 `experiments/train_vim3d_scratch.ps1`
- **Param:** `-Mode {dry,smoke,full}` (mặc định smoke), `-DataRoot ..\..\SAG_3D_DESS_v1`, `-OutputDir`,
  `-Epochs 100`, `-BatchSize 2`, `-EncoderDim 192`, `-EncoderDepth 12`, `-MambaBackend auto`, `-Synthetic`.
- **Resolve Python:** ưu tiên `.venv` dùng chung (2 cấp trên workspace) → `mrivenv` local → `python`. Đã có
  **UTF-8 BOM** để PowerShell 5.1 đọc đúng ký tự tiếng Việt/em-dash.
- **Push/Pop-Location** về Train-from-scratch root để `python -m src.train_vim3d_classifier` import được `src`.
- **Mode:** `dry` → `--dry-run` + limit 4; `smoke` → limit 32, 1 epoch; `full` → tham số đầy đủ.
  `-Synthetic` → thêm `--synthetic --allow-debug-fallback --num-workers 0`.

---

## 4. Pipeline end-to-end (Train-from-scratch)

1. **Dataset loading:** `MRINumpyDataset(return_label=True)` → `(volume (1,120,160,160), kl_grade)`; normalize minmax;
   augment light (train). Synthetic có label cho smoke.
2. **ViM classifier từ đầu:** `VisionMamba3DClassifier` random init (Tiny dim=192, depth=12).
3. **Kiến trúc:** `PatchEmbed3D` → +pos_embed sinusoidal → `BidirVimBlock × 12` → `encoder_norm` → **mean pool**
   → head `LN→Dropout→Linear(192,5)` → logits `(B,5)`. Không masking, không CLS token.
4. **Loss / optimizer / scheduler:** FocalLoss(γ=1.2) + balanced class weights; AdamW 2-group
   (**encoder_lr 3e-4 / head_lr 1e-3** — cao hơn fine-tune vì học từ đầu); OneCycleLR; AMP (CUDA).
5. **Training loop:** grad accum + clip + AMP; best theo `val_macro_f1`; cuối load `best.pt` → test.
6. **Dry/smoke/full launcher:** xem 3.7.
7. **Khác với `MAE_finetune`:** đây **random init** (không load pretrained encoder); LR encoder cao; dim/depth khác
   (192/12 vs 384/8). MAE_finetune nạp `encoder_best.pt` của Stage 1 và dùng LR encoder thấp (1e-5).
8. **Khi nào hữu ích như baseline:** so accuracy/macro-F1/kappa của ViM-scratch với ViM-pretrained (Stage 2) để
   định lượng **đóng góp của Stage 1 pretraining**.

---

## 5. Checkpoint and data contracts

| Hạng mục | Giá trị |
|----------|---------|
| Input volume | `(B, 1, 120, 160, 160)` normalize `[0,1]` |
| Patch / grid / tokens | `(12,16,16)` → `(10,10,10)` → 1000 |
| Label | int KL 0–4 (`kl_grade`); `num_classes=5` |
| CSV split | `train.csv / validation.csv / test.csv` (cột `mri_path`, `kl_grade`) |
| encoder_dim / depth | **192 / 12** (Tiny) — KHÁC Stage 1/Stage 2 (384/8) |
| Checkpoint `best.pt` | `model_state_dict`, `optimizer/scheduler/scaler_state_dict`, `args`, `model_config`, `best_score`, `global_step`, `epoch`, `metrics` |
| Backend | `--mamba-backend auto` (mamba_ssm nếu có, ngược lại fallback nếu `--synthetic/--allow-debug-fallback`) |
| Hợp lệ khoa học | chỉ khi backend = `mamba_ssm`. Fallback = smoke-only |

> Lưu ý: checkpoint của Train-from-scratch là **classifier đầy đủ** (cho baseline), KHÔNG phải `encoder_best.pt`
> kiểu Stage 1; nó **không** dùng làm input cho Stage 2.

---

## 6. Chạy trên local Windows CPU (an toàn, không khoa học)

> Chạy từ `Train-from-scratch/`, dùng `.venv` dùng chung.

```powershell
# Compile
..\..\.venv\Scripts\python.exe -m compileall -q src

# Dry-run (synthetic, build + 1 forward) — qua launcher (tự resolve .venv, Push/Pop)
experiments\train_vim3d_scratch.ps1 -Mode dry -Synthetic -EncoderDim 192 -EncoderDepth 2 -BatchSize 1 -LimitSamples 2

# Smoke (1 epoch, synthetic)
experiments\train_vim3d_scratch.ps1 -Mode smoke -Synthetic -EncoderDepth 2 -BatchSize 1

# Hoặc trực tiếp (module mode, từ Train-from-scratch/):
..\..\.venv\Scripts\python.exe -m src.train_vim3d_classifier --synthetic --limit-samples 2 `
    --encoder-depth 2 --batch-size 1 --device cpu --dry-run
```

- **Verify gì:** import OK, logits `(1,5)`, pipeline chạy, checkpoint/CSV ghi được.
- **KHÔNG hợp lệ khoa học:** mọi run synthetic/fallback (có WARNING DebugFallback).

---

## 7. Chạy trên CUDA / Linux / Kaggle (official, true Mamba)

| Hạng mục | Giá trị |
|----------|---------|
| Môi trường | Linux + CUDA GPU |
| Dependencies | `pip install -r requirements.txt` + `pip install mamba-ssm causal-conv1d` |
| Data path | `--data-root .../SAG_3D_DESS_v1` (train/val/test.csv + MRI_Numpy/) |
| Output | `--output-dir output/vim3d_scratch` |

```powershell
# Full run (Windows + CUDA, qua launcher)
experiments\train_vim3d_scratch.ps1 -Mode full -DataRoot "C:\path\SAG_3D_DESS_v1" -EncoderDim 192 -EncoderDepth 12 -Epochs 100
```
```bash
# Hoặc trực tiếp trên Linux/Kaggle (module mode, từ Train-from-scratch/):
python -m src.train_vim3d_classifier \
    --data-root /path/SAG_3D_DESS_v1 --train-csv train.csv --val-csv validation.csv --test-csv test.csv \
    --output-dir output/vim3d_scratch \
    --encoder-dim 192 --encoder-depth 12 --num-classes 5 --mamba-backend auto \
    --epochs 100 --batch-size 2 --encoder-lr 3e-4 --head-lr 1e-3 --weight-decay 0.05 \
    --loss focal --focal-gamma 1.2 --class-weights balanced \
    --normalization minmax --augment light --amp --seed 42
```

- **CLI quan trọng:** KHÔNG `--synthetic`/`--allow-debug-fallback` (để bắt buộc true Mamba; thiếu mamba_ssm → RuntimeError).
  `--mamba-backend auto` hoặc `mamba_ssm`. `--amp` bật mixed precision.
- **Output kỳ vọng:** `vim3d_log.csv`, `best.pt`, `test_metrics.json`, `vim3d_setup.json`.
- **Cách biết true Mamba hay fallback:** `vim3d_setup.json` → `encoder_backend` phải `"mamba_ssm"`; log in
  `SSM backend: mamba_ssm` và KHÔNG có WARNING DebugFallback.
- **Khác Stage 2 fine-tuning:** không có bước load `encoder_best.pt`; encoder học từ đầu.

---

## 8. DebugFallback vs true Mamba

- **`DebugFallbackBidirSSM`** = Conv1d fallback, chỉ cho shape/smoke Windows/CPU; **không khoa học**; in WARNING mỗi forward.
- **True Mamba** cần `mamba_ssm`+`causal-conv1d` (Linux/CUDA). Chỉ kết quả true Mamba mới đưa vào báo cáo/so sánh.
- **`_build_ssm_mixer`** fail-fast: `backend ∈ {auto, mamba_ssm}` mà không có mamba_ssm và không cho fallback → RuntimeError.
- **Backend phải nhất quán** trong cùng một run (toàn bộ block dùng cùng backend, lấy từ block[0]).
- Vì Train-from-scratch **không** export/nạp `encoder_best.pt`, không có rủi ro "trộn checkpoint backend" như Stage 2;
  nhưng vẫn KHÔNG được báo cáo kết quả chạy bằng fallback.

---

## 9. Current readiness / TODO

- **Đã implement:** đầy đủ classifier ViM + training + launcher + dataset (synthetic có label).
- **Đã verify (CPU):** `compileall src` OK; launcher đã chạy dry/smoke synthetic thành công ở các phiên trước
  (logits `(1,5)`, "Done!", exit 0); launcher đã được sửa resolve `.venv` dùng chung + thêm UTF-8 BOM cho PS 5.1.
- **Còn lại (CUDA-only):** chạy full run **true Mamba** trên Linux/CUDA để có kết quả baseline thật.
- **Doc/mismatch:** không phát hiện stale. (Lưu ý: `PROJECT_BUILD_PLAN_VI.md` ở thư mục cha mô tả Train-from-scratch
  là "Task 1 đã hoạt động" — đúng.)
- **Rủi ro trước train thật:** depth=12 + dim=192 trên 1000 token, memory; AMP+Mamba stability; LR scratch cao
  (3e-4/1e-3) cần theo dõi overfit (dataset KL nhỏ, imbalanced).

---

## 10. Quick reference

- **Lệnh quan trọng:** `experiments\train_vim3d_scratch.ps1 -Mode dry -Synthetic` (CPU dry);
  `-Mode smoke -Synthetic` (CPU smoke); `-Mode full -DataRoot ...` (real, cần CUDA).
- **File quan trọng:** `src/models/vim3d.py` (BidirVimBlock), `src/models/vim3d_classifier.py` (classifier),
  `src/losses/classification_loss.py` (loss), `src/engine/train_engine.py` (engine),
  `src/train_vim3d_classifier.py` (entry point orchestrator).
- **Output quan trọng:** `output/<run>/best.pt`, `test_metrics.json`, `vim3d_log.csv`.
- **Lỗi thường gặp cần tránh:** (1) nhầm folder này là fine-tuning từ pretrained — KHÔNG, đây là **random init**;
  (2) báo cáo kết quả chạy bằng fallback; (3) chạy `python src/train_vim3d_classifier.py` trực tiếp thay vì
  `-m src.train_vim3d_classifier` (sẽ lỗi import `src`); (4) đặt encoder-dim/depth khác mục tiêu so sánh.
