> Historical report. Run the commands only at the revision used for the experiment. Current commands are in the [usage guide](usage.md).

> Historical document: the main OLCO DAG-latent implementation was removed on 2026-11-20. These results/design notes are preserved; use the corresponding historical Git revision for executable code. Current usage: [continuous pilot](continuous_pilot.md).

# Báo cáo PV-DAG v2 — 10/11/2026

## A. Code changes

Đã sửa repo local trên nhánh main, dựa trên HEAD `0700683`. `python run.py` mặc định chạy PV-DAG v2. Không push GitHub và không chạy toàn bộ benchmark 10.000 FE.

- `utils/shared_dag_policy.py`: giữ shared-v1, tên state_dict, initialization, sampling và likelihood; chỉ thêm interface gate/metadata không tạo parameters mới.
- `utils/per_variable_layers.py`: VariableWiseLinear với W[target,input,output], b[target,output], batched step/all và fan-in initialization đúng.
- `utils/per_variable_policy.py`: PerVariableMLP, PV-DAG dense backbone + sparse correction và pervar-legacy matched encoding.
- `utils/olco_utils.py`: factory ba architectures, version IDs, metadata/capacity counts; giữ re-export DAGResidualPolicy.
- `main_olco.py`: default mới, CLI widths/depth, gamma, sparse bound, legacy encoding và validation.
- `utils/estimators.py`: chỉ thay interface regularization để chọn beta/gamma; không đổi PPO/REINFORCE.
- `eda_strategies/OLCO.py`, `environment/runner.py`: logging gamma/correction, metadata và checkpoint versioning; giữ update rules/counters.
- `utils/checkpoints.py`: suy ra shared-v1 từ checkpoint cũ và strict load cho cả ba IDs, không migrate weights.
- `utils/diagnostics.py`, `utils/logging_utils.py`, `plot.py`: metrics/gates chung, centered logit contribution, giữ TXT và CONFIG/TRAIN/DONE.
- `scripts/sweep_phase1.py`: sáu ablation IDs mới; aliases cũ tiếp tục shared-v1; export observed FE checkpoints.
- Tests: thêm hai module PV-DAG và fixture reference v1; giữ tests cũ, chỉ chỉ định shared-v1 tường minh cho tests beta-specific.
- README, CLI, usage và pyproject được cập nhật. `docs/refactor_report.md` được đánh dấu là báo cáo lịch sử shared-v1. Không xóa implementation cũ; factory vẫn sử dụng nó.

## B. Mathematical correctness

Với j = sigma[k], PV-DAG tính:

```text
ell_j = dense_j(masked_prefix) + gamma_j * sparse_bound * tanh(raw_sparse_j(masked_parents))
gamma_j = sigmoid(gamma_logits[j]), khởi tạo 0.5
```

Dense output không có final tanh/clamp. Sparse-only dùng raw sparse logits. Binary dùng masked spin (-1/+1/0); NK3 dùng masked one-hot. PV-DAG không có embeddings.

Teacher forcing tính `prefix_by_target = ranks[:,:,None] > ranks[:,None,:]`, rồi `parents = adjacency.transpose(1,2) & prefix_by_target`. Networks dùng natural variable IDs; chỉ gather theo permutation sau khi có logits [B,target,D]. Sampling chọn W[variable] trong mỗi bước. Gradient không lan sang target khác do batching.

Pervar-legacy giữ `sparse + beta * bounded_dense`; matched-v1 giữ encoding, target embeddings, widths và depth của shared-v1. Thay parameter sharing làm tăng tổng capacity vì weights được nhân bản độc lập.

PPO conditional ratio/clipping, minibatches/epochs, rewards/baselines và graph policy gradient không đổi. Fixed graph không có optimizer/update; learned graph dùng implementation hiện có. Beta/gamma penalties có coefficient riêng, mặc định 0. Neural diagnostics không thêm FE.

## C. Architecture comparison

QUBO n=128, D=2, default dimensions, hybrid learned gate:

| Architecture/mode | Dense | Sparse | Gate | Total |
|---|---:|---:|---:|---:|
| shared-v1 hybrid, hidden64 x2, embedding16 | 32.002 | 32.002 | 128 | 64.132 |
| pervar-legacy hybrid, matched-v1, hidden64 x2, embedding16 | 3.836.160 | 3.836.160 | 128 | 7.672.448 |
| PV-DAG hybrid, dense20/sparse8 x2, masked spin | 389.376 | 143.616 | 128 | 533.120 |
| PV-DAG dense-only | 389.376 | 0 | 0 | 389.376 |
| PV-DAG sparse-only | 0 | 143.616 | 0 | 143.616 |

Graph parameters báo riêng: fixed = 0 trainable parameters; learned n128 = 16.384 edge logits. Không cộng graph parameters vào các tổng neural trên. Pervar-legacy `--legacy-encoding masked` không còn là pure sharing ablation. PV-DAG so với shared-v1 đồng thời đổi encoding, widths, combiner và gate initialization; chưa thể quy hiệu quả cho riêng một thay đổi.

## D. Verification

- Trước sửa: 112 tests pass. Sau sửa: **271 tests pass, 0 fail** trên CPU/CUDA hiện có.
- Coverage gồm 90 combinations hợp lệ của architecture/problem/optimizer/policy-mode/graph-mode, partial batch, FE, checkpoints và zero-FE diagnostics.
- Kiểm tra exact parameter counts; target indexing/gradient isolation; batched teacher forcing không gọi step network; normalization bằng enumeration; sampling/teacher forcing; differentiable chunked cross-structure likelihood.
- REINFORCE và graph gradients khớp exact expectation trên tiny binary/ternary instances.
- Shared-v1 khớp tuyệt đối logits, sampled solutions và state hash của fixture lấy trước refactor.
- Nạp được checkpoint shared-v1 thực từ historical runs và chạy frozen diagnostics, không objective call hay optimizer.step.
- Hash của 24 checkpoint lịch sử đã kiểm tra đều không đổi. Benchmark definitions, reward và structural sampling core không đổi.
- Replay CUDA seed0 trong process mới khớp hai batch đầu/20 FE của run CUDA500 FE: mọi metric trừ elapsed.
- Log/figures/checkpoints validation, smoke và pytest cache được dọn sau kiểm tra; giữ báo cáo tổng hợp này làm deliverable.

### Actual CPU smoke

PUBOi QUBO128 type5 instance1, seed0, 20 FE, population10, PPO4:

| Model | Best |
|---|---:|
| shared-v1 hybrid | 348 |
| pervar-legacy hybrid | 218 |
| PV-DAG hybrid | 340 |
| PV-DAG dense-only | 128 |
| PV-DAG sparse-only | 226 |

PV-DAG CPU NK và NK3 n8, 20 FE cũng chạy thành công: NK best 0,651164 (REINFORCE); NK3 best 0,643447 (PPO). GPU integration tests bao phủ cả ba architectures với PPO/REINFORCE.

### Actual paired CUDA smoke

NVIDIA GeForce RTX 3050 Laptop GPU; PUBOi QUBO128 type5 instance1, 500 FE, population10, PPO4, minibatch10, lr0.001, fixed Bernoulli p0.05, random order. Cùng PPO settings; save interval tăng cho smoke để chỉ lưu checkpoint cuối, không thay update algorithm.

| Model | Seed | Best | Mean population | Mean gamma | Correction/dense | Delta graph KL | Elapsed (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| shared-v1 | 0 | 470 | 294,00 | NA | NA | NA | 36,69 |
| pervar-legacy | 0 | 520 | 481,60 | NA | NA | NA | 59,77 |
| pervar-dag | 0 | 412 | 52,40 | 0,502000 | 0,374645 | 0,012949 | 58,34 |
| pervar-dag | 1 | 560 | 418,60 | 0,503624 | 0,314733 | 0,014430 | 56,86 |
| pervar-dag | 2 | 388 | 170,20 | 0,503495 | 0,355397 | 0,014128 | 42,85 |

PV-DAG ba seeds: mean best = 453,33, sample SD = 93,15. Đây là smoke data, chưa phải benchmark kết luận chất lượng. Chỉ seed0 có paired shared/legacy controls. Timing chỉ tham khảo, không phải controlled compute benchmark; không khẳng định tốt hơn RL-EDA.

## E. Experiment readiness

Các lệnh dưới đây chạy fresh, thư mục output phải mới. Đổi tên `--out` nếu đã tồn tại. Default PPO epochs vẫn 4; không tự đổi sang 50.

```powershell
$quboArgs = @("--problem", "qubo", "--n", "128", "--epistasis", "5", "--instance-source", "rl-eda", "--instance", "1", "--graph-mode", "fixed", "--optimizer", "ppo", "--budget", "10000", "--batch-size", "10", "--ppo-epochs", "4", "--ppo-minibatch-size", "10", "--seed", "0", "--device", "cuda")
python run.py @quboArgs --policy-arch pervar-dag --policy-mode hybrid --dense-hidden 20 --sparse-hidden 8 --gamma-mode learned --gamma-init 0.5 --out runs/pvdag-main
python run.py @quboArgs --policy-arch shared-v1 --policy-mode hybrid --out runs/pvdag-shared-baseline
python run.py @quboArgs --policy-arch pervar-legacy --policy-mode hybrid --legacy-encoding matched-v1 --out runs/pvdag-pervar-legacy
python run.py @quboArgs --policy-arch pervar-dag --policy-mode dense-only --out runs/pvdag-dense-only
python scripts/sweep_phase1.py --problems qubo --n 128 --epistasis 5 --instance-source rl-eda --instances 1 --seeds 0 1 2 --ablations shared-v1-hybrid pervar-legacy-hybrid pervar-dag-hybrid pervar-dag-dense-only pervar-dag-sparse-only --budget 10000 --batch-size 10 --ppo-epochs 4 --ppo-minibatch-size 10 --device cuda
```

Sweep trên là 15 runs; thêm `--dry-run` để xem trước. Thêm `pervar-dag-learned-graph` khi cần. Các aliases ablation cũ tiếp tục trỏ shared-v1. Sweep lưu observed FE checkpoints 500/1000/2000/5000/10000; best/mean/diversity/KL/gate/contribution/runtime đều có trong metrics.

## F. Remaining risks

- Per-variable models lớn hơn shared-v1; pervar-legacy matched encoding đặc biệt lớn (7,67M parameters ở n128).
- Gather và batched matrix multiplication theo target có overhead GPU; cùng FE không có nghĩa cùng FLOPs hoặc wall time.
- Có thể overfit population nhỏ và sớm giảm diversity; smoke500 FE không đánh giá được dài hạn.
- Dense backbone có thể lấn át sparse correction; cần xem correction ratio, gamma và delta_graph cùng chất lượng nghiệm.
- Learned graph vẫn có score-function gradient variance như trước; default fixed tránh thêm yếu tố này vào main architecture test.
- PPO vẫn là per-decision surrogate, có thể nhạy với epochs/lr/reward scale; chưa tuning lại trong task này.
- Chưa chạy benchmark matched 10.000 FE nhiều instance/seed để so RL-EDA. Không có kết luận superiority.
- Optional shared-dense-backbone chưa được thêm; ba architectures bắt buộc đã implement và được factory sử dụng.
