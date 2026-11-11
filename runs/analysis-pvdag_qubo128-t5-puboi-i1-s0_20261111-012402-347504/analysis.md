# Phân tích RL-DAG/PV-DAG — 11/11/2026

Kết luận chính: run 50 epochs chạy đủ 10.000 FE và 50.000 updates nhưng kém run 4 epochs trên instance/seed hiện có. Log ủng hộ giả thuyết cập nhật quá mạnh trên population nhỏ, gây hội tụ sớm xen kẽ các đợt mất ổn định. Chưa có cơ sở kết luận cần tăng capacity hay học graph phức tạp hơn.

## Dữ liệu và giới hạn so sánh

- PV-DAG 4 epochs: `../pvdag-main/`.
- PV-DAG 50 epochs: `../olco-pervar-dag_qubo128-t5-puboi-i1-s0_20261110-223547-386390/`.
- Cùng PUBOi QUBO128, type5, instance1, seed0, population10, budget10.000, lr0.001, raw reward + EMA, fixed Bernoulli DAG p0.05, dense20/sparse8, hai hidden layers, gamma learned init0.5.
- Minibatch config lần lượt 32 và 10, nhưng cả hai đều là một minibatch chứa đủ population10. Khác biệt huấn luyện chính là số PPO epochs. Cùng seed không đồng nghĩa cùng mẫu sau các updates khác nhau.
- Source SHA256 của instance khớp. Baseline RL-EDA được lấy đúng instance1/seed0 và đổi dấu sang maximizing fitness. Learning curve RL-EDA cũ chỉ có aggregate ba instances nên không dùng nó làm curve riêng instance1.
- Đây là một cặp seed/instance, chưa phải kết luận thống kê tổng quát. Không sửa source thuật toán và không chạy thêm optimization updates.

## Kết quả cuối

| Cấu hình | FE | Generator updates | Best | Mean batch cuối | Thời gian |
|---|---:|---:|---:|---:|---:|
| PV-DAG 4 epochs | 10.000 | 4.000 | 822 | 815,2 | 16,9 phút |
| PV-DAG 50 epochs | 10.000 | 50.000 | 708 | 573,2 | 32,5 phút |
| RL-EDA nb_train50, cùng instance/seed | 10.000 | 50.000 | 950 | không có riêng trong log cũ | không so trực tiếp |

Run 50 epochs thấp hơn run 4 epochs 114 điểm, tương đương 13,9%; thấp hơn RL-EDA 242 điểm, tương đương 25,5%. Thời gian chỉ tham khảo vì không có thí nghiệm timing được kiểm soát. RL-EDA chạy batched ba instances, không được chia wall time đơn giản cho ba để gọi là thời gian từng instance.

| FE | Best 4 epochs | Best 50 epochs |
|---|---:|---:|
| 500 | 412 | 420 |
| 1.000 | 652 | 472 |
| 2.000 | 720 | 506 |
| 3.000 | 754 | 580 |
| 5.000 | 796 | 658 |
| 10.000 | 822 | 708 |

Run 50 epochs khai thác nhanh ban đầu nhưng không duy trì lợi thế. Toàn bộ checkpoint metrics được xuất ở `fe_checkpoints.csv`; hình gồm sáu panels ở `learning_diagnostics.png` và PDF cùng tên.

## 1. Mất ổn định khi lặp nhiều updates trên batch10

| Chỉ số conditional PPO KL | 4 epochs | 50 epochs |
|---|---:|---:|
| Median | 0,000154 | 0,04164 |
| P90 | 0,001525 | 0,23373 |
| Max | 0,00631 | 3,96920 |
| Batch có KL >0,01 | 0/1.000 | 843/1.000 |

Đây là sampled approximate KL trung bình theo decisions trên old rollout contexts, không phải exact solution-level KL. Nó vẫn cho thấy mức dịch chuyển vượt xa run 4 epochs. PPO clipping không tự bảo đảm một hard trust region; sau 50 updates, nhiều context có thể vượt clipping do các context khác tiếp tục đẩy weights.

Một đợt rõ nhất:

| FE | Best | Mean batch | Conditional KL | Clip fraction |
|---|---:|---:|---:|---:|
| 3.310 | 624 | 561,2 | 0,159 | 5,6% |
| 3.340 | 624 | 245,0 | 3,969 | 80,0% |
| 3.350 | 624 | −4,2 | 2,335 | 84,9% |
| 3.360 | 624 | −5,4 | 1,417 | 90,5% |

Các đợt tương tự xuất hiện quanh 5.700–5.900 và 8.500–8.700 FE. Best-so-far là bộ nhớ nghiệm tốt nhất nên không giảm theo policy; chỉ nhìn cột best sẽ không thấy những lần mean fitness bị mất. Ở 5.800 FE, clip fraction chạm 100%.

Không thấy NaN/Inf trong các metric số được phân tích. Đây không phải bằng chứng gradient overflow: gradient norm lớn nhất đã log ở run50 khoảng 8,63, còn run4 khoảng 14,07. Vấn đề nổi bật là dịch chuyển policy tích lũy, không phải chỉ một gradient lớn.

Graph mode là fixed, graph updates = 0 và graph gradient norm = 0. Giá trị graph_loss lớn trong log không phải bằng chứng graph prior đang học hoặc phát nổ; nó chỉ là scalar được ghi lại từ score-function expression khi graph optimizer không hoạt động.

## 2. Exploration giảm quá sớm, sau đó phục hồi theo cách không ổn định

Ở 1.000 FE:

- Entropy conditional post-update: 4 epochs = 0,3034; 50 epochs = 0,001925 nats/variable.
- Population Hamming: 4 epochs = 0,2217; 50 epochs = 0,02049. Với 128 bits, hai nghiệm trong population50 chỉ khác trung bình khoảng 2,62 bits.
- Trong run50, 772/1.000 batches có conditional entropy <0,01.

Nhưng run50 không collapse vĩnh viễn: entropy/Hamming tăng vọt trong các đợt mean fitness rơi về gần ngẫu nhiên, rồi policy lại tập trung. Cumulative duplicate rate của run50 thấp hơn run4 (27,39% so với 34,1%) không chứng minh exploration tốt hơn; nhiều nghiệm mới xuất hiện cùng các đợt mất chất lượng.

Giới hạn metric: Hamming và mean reward đến từ population được sinh trước update; entropy/KL được tính sau update trên các prefix của population đó. Entropy này không phải entropy đầy đủ của mixture qua mọi graph/permutation hoặc của fresh rollouts sau update. Không suy ra toàn bộ phân phối đã đơn mode chỉ từ conditional entropy nhỏ.

## 3. Sparse branch không bị gate triệt tiêu

Run50 cuối:

- Mean gamma = 0,5436; range ≈0,4179–0,6530. Không có gate collapse về 0.
- Dense centered-logit std ≈4,483; actual sparse correction std ≈0,726.
- Correction/dense norm ratio ≈0,1444; logged KL(hybrid || dense) ≈0,000842.
- Sparse gradient norm ≈0,00490; dense ≈0,05694. Hai branches khác số parameters nên không dùng tỷ lệ norm này làm bằng chứng duy nhất về đóng góp.

Các số này phù hợp với dense backbone chi phối trên rollout contexts cuối. Tuy nhiên, `delta_graph` bỏ toàn bộ sparse branch, gồm cả bias; nó không đo thuần thông tin từ graph.

Đã kiểm tra checkpoint đóng băng, dùng saved best solution, bốn fixed orders và 32 graphs/order, không query objective:

| Probe cục bộ, nats/decision | 4 epochs | 50 epochs |
|---|---:|---:|
| Graph Jensen–Shannon sensitivity | 0,0000203 | 0,006338 |
| KL(hybrid graph || hybrid empty graph) | 0,0000221 | 0,008906 |
| KL(hybrid || removed sparse) | 0,001995 | 0,032222 |

Graph vẫn ảnh hưởng tới xác suất, đặc biệt ở best-solution contexts của run50. Không thể kết luận sparse/DAG vô dụng hoặc I(G;X)≈0. Probe này không đại diện cho mọi context và không đo lợi ích fitness.

Một probe khác sinh 128 nghiệm chưa chấm điểm từ mỗi final policy: khoảng cách tới saved best trung bình là 1,34 bits cho run4 và 54,55 bits cho run50. Điều này cho thấy final policy50 đã đổi mode mạnh so với nghiệm tốt nhất lưu lại; không suy ra fitness các nghiệm mới thấp hơn vì chúng không được đánh giá.

Tất cả probe dùng **0 diagnostic objective evaluations**, **0 optimization FE**, không optimizer.step và không sửa checkpoint. Chi tiết ở `graph_probe.json` và script cùng tên.

## Hướng cải tiến theo thứ tự ưu tiên

### P1. Kiểm soát độ dịch chuyển policy

Thử ngay bằng CLI hiện có: giữ 50 epochs để đối chiếu số updates, giảm lr từ 0,001 xuống 0,0003. Đây là một ablation, chưa có kết quả đảm bảo.

```powershell
python run.py --problem qubo --n 128 --epistasis 5 --instance-source rl-eda --instance 1 --policy-arch pervar-dag --graph-mode fixed --optimizer ppo --budget 10000 --batch-size 10 --ppo-epochs 50 --ppo-minibatch-size 10 --lr 0.0003 --seed 0 --device cuda
```

Cải tiến code được ưu tiên: KL guard/early stopping theo epoch, dùng 50 như upper bound. Ngưỡng conditional KL 0,005–0,01 chỉ là điểm bắt đầu để thử trên bài toán này. Nên lưu full old categorical probabilities rồi tính exact categorical KL trên mỗi old prefix để kiểm soát update, thay vì chỉ dựa trên sampled action proxy.

Nếu early-stop, phải log epochs requested/used, actual generator updates và KL trước/sau từng epoch. Không gọi nó là đúng 50 updates nếu thực tế dừng sớm. Giữ fixed50 hiện tại làm đối chứng. Có thể thử KL penalty hoặc giảm lr thích nghi ở ablation riêng; không cộng mọi thay đổi cùng lúc.

### P2. Ổn định advantage scale và duy trì exploration

Raw reward dùng scalar EMA có thể tạo advantage lớn/trễ khi quality giảm. Tái dựng EMA theo mean population cho thấy các batch có mean advantage âm có KL trung bình ≈0,343, so với ≈0,058 khi dương. Đây là tương quan, không phải chứng minh EMA gây reset; log hiện chưa có per-sample advantage để kết luận tất cả samples cùng dấu.

- Thêm log advantage mean/std/min/max và fraction negative theo batch.
- Nếu muốn giữ raw expected-fitness PG, thử scale bằng running reward std của các batch trước; nêu rõ gradient được scale như adaptive step size.
- `--utility rank --baseline none` đã có sẵn, nhưng đổi sang rank utility là một surrogate ablation, không được gọi là cùng raw-fitness objective hay cùng loss RL-EDA.
- Policy entropy bonus hoặc probability-floor/temperature nhất quán giữa sampling và likelihood là các hướng cần thêm code. `--graph-entropy-coef` hiện có chỉ tác động graph prior, không sửa policy entropy collapse.

### P3. Đo lợi ích DAG bằng ablations kiểm soát

Sau khi PPO ổn định, so hybrid, gamma-zero và empty-DAG (p=0), cùng settings/instances/seeds. Gamma-zero trong hybrid giúp giữ cách khởi tạo dense/sparse gần đối chứng hơn dense-only, vì dense-only bỏ sparse initialization và thay RNG consumption. Khi cần isolate tuyệt đối, copy cùng initial dense weights trong harness đối chứng.

Dense-only vẫn là đối chứng thực dụng, nhưng phải nêu khác biệt capacity/initialization. Xem đồng thời best/mean fitness, correction ratio, graph sensitivity và diversity. Gamma tăng hoặc graph sensitivity tăng chưa chứng minh fitness tăng.

Nếu bounded sparse correction bị dense scale lấn át sau khi đã ổn định updates, thử centered dense-logit regularization hoặc scale control như một architecture ablation riêng. Không cần tăng widths hoặc thêm learned-graph generator trước khi biết nguồn nghẽn.

### P4. Baseline/credit assignment theo prefix — nghiên cứu sau

Một prefix-value baseline b_j(prefix,G,sigma), không phụ thuộc action x_j, có thể giảm nhiễu khi cùng một reward toàn nghiệm được broadcast cho 128 decisions. Cần tránh action leakage và fit/evaluate baseline trên cùng samples theo cách gây bias. Đây là thay đổi phương pháp cần implementation/tests riêng, không phải hyperparameter đã có.

## Kế hoạch thử nghiệm gọn

1. Ba configs: 4 epochs/lr0,001; 50 epochs/lr0,001; 50 epochs/lr0,0003. Cùng raw+EMA, instance1, seed0–2, population10, FE10.000. Tổng 9 runs; đã có hai seed0 controls nên còn 7 runs mới nếu tái sử dụng cấu hình hiện có.
2. Không tự chạy các run này trong lần phân tích. Có thể screening ở 2.000 FE trước; không so best screening với RL-EDA 10.000 FE.
3. Sau khi tìm update schedule ổn định, kiểm tra gamma-zero/empty-DAG/dense-only và mở rộng instances. Tuning budget phải được ghi rõ; matching 50 updates không làm hai thuật toán có cùng loss, capacity hoặc compute.

Kết quả hiện có đủ để ưu tiên stability/exploration, chưa đủ để khẳng định RL-DAG tốt hơn RL-EDA hoặc bác bỏ lợi ích sparse DAG.
