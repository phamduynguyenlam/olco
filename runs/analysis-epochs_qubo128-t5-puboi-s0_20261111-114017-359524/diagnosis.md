# Chẩn đoán số epoch: RL-DAG và RL-EDA

## Kết quả đã hoàn tất

RL-EDA 4 epoch mới: instance 1/2/3, seed 0, best = 918 / 961 / 834, mean cuối = 847.8 / 912.6 / 789.6; best trung bình = 904.33. Mỗi instance dùng 10.000 FE và 4.000 updates; toàn bộ ba instance dùng 30.000 objective evaluations.
RL-EDA 50 epoch trước đó, cùng seed và instance: best = 950 / 961 / 924, trung bình 945.00. Tăng epoch không gây suy giảm trong các kết quả RL-EDA này, nhưng chỉ có một seed để đối chiếu.
PV-DAG instance 1 seed 0: 4 epoch không KL best 822, mean cuối 815.2; 50 epoch không KL best 708, mean 573.2; 50 epoch KL 0.1 best 772, mean 597.4.

## Bằng chứng từ learning curves

PV-DAG 4 epoch: median sampled approximate KL 0.00015354, max 0.00630842, không population nào >0.01.
PV-DAG 50 epoch không KL: median 0.0416396, max 3.96920, 843/1000 population >0.01.
PV-DAG 50 epoch KL 0.1: median 0.00868867, max 3.23429, 476/1000 population >0.01.
Mốc 0.01 chỉ dùng mô tả mức drift giữa các run, không phải một ngưỡng an toàn đã kiểm chứng.

Trong run 50 epoch không KL, ở FE 5700/5710/5720, mean reward = 629.8 / 457.6 / 38.4. Baseline EMA trước batch, tái dựng đúng từ CSV với decay 0.9 và initial 0, bằng 647.45 / 645.68 / 626.87; mean advantage = -17.65 / -188.08 / -588.47. KL sau update = 0.421 / 1.626 / 2.791; entropy tăng 0.0285 / 0.0819 / 0.2093.
Trong run KL 0.1, FE 7780/7790/7800 có mean reward 668 / 208.8 / 33.8; mean advantage -85.89 / -536.50 / -657.85; exact KL 1.055 / 3.822 / 2.112.
Lưu ý thứ tự: mean_reward là nghiệm sinh TRƯỚC update ở dòng đó, KL và entropy đo SAU update. Không thể nói KL trong cùng dòng gây ra mean_reward của dòng đó; cần xem chuỗi dòng liên tiếp.

## Cơ chế có khả năng cao

1. Population chỉ có 10 nghiệm, nhưng 50 epoch lặp lại gradient trên đúng population, advantage và rollout context cũ. Đây là tăng 12.5 lần số update so với 4 epoch mà không tăng dữ liệu mới. Loss surrogate càng được tối ưu lâu, phân phối sampling mới càng có thể lệch khỏi những prefix cũ mà loss đang đánh giá.
2. Advantage dùng raw reward trừ EMA của các population trước. Khi policy đã gần deterministic, một đợt reward giảm làm nhiều advantage âm và EMA giảm chậm. Tối ưu mạnh trên advantage âm có thể hạ xác suất các action hiện đang phổ biến, khiến population tiếp theo kém hơn, EMA tiếp tục quá cao và tín hiệu âm mạnh thêm. Log phù hợp với vòng phản hồi này; chưa có ablation tách riêng baseline nên đây là chẩn đoán, không phải chứng minh nhân quả.
3. PPO clipping chỉ làm phẳng một số nhánh của surrogate, không chiếu tham số về trust region và không chặn KL. Ratio theo từng action cũng không giới hạn chặt phân phối nghiệm 128 biến. Adam momentum và tương tác giữa các context có thể tiếp tục thay đổi xác suất khi một số mẫu đã bị clip.
4. KL 0.1 được tính đúng nhưng yếu tương đối với raw advantage có độ lớn hàng trăm. FE 7790: exact KL 3.82245, penalty 0.38225, total policy loss 440.52823. Đây là bằng chứng về khác biệt thang giá trị loss, không tự nó chứng minh tỷ lệ gradient của hai thành phần.
5. RL-EDA không có cùng loss: rank weights trong [-1,1], KL coefficient beta=1, xác suất clamp trong [0.001,0.999], Adam được tạo mới mỗi population. RL-DAG dùng raw+EMA, KL 0 hoặc 0.1, persistent Adam và kiến trúc khác. Vì vậy khớp FE và epoch chưa làm mức cập nhật tương đương.

## Hướng kiểm chứng

Ưu tiên ablation giữ nguyên kiến trúc: 4/50 epoch x KL 0/0.1 trên cùng instance/seed. Với 50 epoch, kiểm tra riêng thay raw+EMA bằng rank/no-baseline, hoặc chuẩn hóa scale advantage, không đồng thời thay tất cả. Log per-epoch exact KL và surrogate/KL gradient norms để biết thời điểm mất ổn định. Có thể bổ sung KL early stopping để kiểm soát số update thực tế; chức năng này chưa có trong code. So sánh reset/persistent Adam là ablation sau, không coi là nguyên nhân đã xác nhận.
Chưa sửa thuật toán, chưa chạy thêm training/objective evaluation. File nguồn giữ nguyên và kiểm tra SHA-256. Hình epoch_comparison.png chỉ dùng instance 1; không trộn mean của ba instance RL-EDA với một instance RL-DAG.
