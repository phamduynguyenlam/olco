# Đối chứng cross-training, instance 1 seed 0

Run mới nhất hoàn tất 10.000 FE, 50.000 generator updates: rank reward, no baseline, reset Adam, 50 PPO epoch, KL=1, cross_training=none. Config so với posterior/KL=1 khớp mọi hyperparameter; chỉ khác cross_training, posterior_target, đường dẫn và thời điểm chạy.

| Metric | None, KL=1 | Posterior, KL=1 | None, KL=0.1 |
|---|---:|---:|---:|
| Best cuối | 638 | 748 | 780 |
| Mean population cuối | 425.4 | 555.6 | 598.6 |
| Mean reward 100 population cuối | 374.64 | 486.62 | 384.37 |
| Std mean reward 100 population cuối | 57.41 | 66.84 | 91.26 |
| Trung bình best-so-far qua FE | 598.026 | 711.920 | 702.862 |
| Median exact KL | 0.01426 | 0.01354 | 0.05816 |
| Thời gian CSV (giây) | 1856.58 | 4042.15 | 972.28 |

## Kết luận được dữ liệu hỗ trợ

Ở cùng KL=1, posterior có best cao hơn 110 điểm (17.24%), late population mean cao hơn 111.99 điểm (29.89%), và best-so-far tốt hơn tại mọi mốc FE 500/1000/2000/3000/5000/8000/10000 được kiểm tra. Đây là tín hiệu lợi ích của cross-training trên cặp instance/seed này, chưa phải kết luận thống kê qua nhiều seed hay chứng minh giảm variance của gradient.

Run none/KL=1 đạt best 638 tại FE 5120 rồi plateau đến hết budget. Không có spike exact KL lớn (max 0.02393), nhưng policy dừng ở vùng nghiệm kém. Entropy trung bình 100 population cuối 0.2825, Hamming 0.2792: chưa collapse thành một nghiệm; drift nhỏ không đồng nghĩa với tìm được nghiệm tốt.

Khi không cross-training, KL=0.1 đạt best 780 so với KL=1 chỉ 638 (-18.21%). Điều này phù hợp với khả năng KL=1 quá bảo thủ cho cấu hình rank/50 epoch đang thử, nhưng chưa đủ xác nhận nguyên nhân vì chỉ có một seed. Late population mean gần nhau (384.37 và 374.64), trong khi KL=0.1 dao động mạnh hơn và có nhiều nghiệm cực trị tốt hơn. Không nên đánh giá chỉ bằng final population mean.

Posterior/KL=1 chưa vượt best 780 của none/KL=0.1, nhưng late mean và trung bình best-so-far qua FE tốt hơn. Median KL của posterior được đo trên relabeled contexts; none đo trên generation contexts, nên các số KL là mô tả từng run, không phải phép đo trên cùng tập context.

## Chi phí và bước tiếp theo

Posterior chạy lâu hơn khoảng 2.18 lần đối chứng none/KL=1. Tuy nhiên, theo các mốc wall time đã ghi, tại khoảng 1856.58 giây, posterior đã tới FE 4810 và best 742; none vừa hoàn tất 10.000 FE với best 638. Cần thận trọng khi quy chênh lệch thời gian cho thuật toán vì các lượt chạy không đồng thời; riêng overhead MH đã được đo trong run posterior trước đó.

Ô còn thiếu trong ablation 2x2 là posterior/KL=0.1: giữ instance 1, seed 0, rank, reset Adam, 50 epoch và toàn bộ MH settings như cũ, chỉ đổi KL=1 thành 0.1. Run này sẽ so được riêng hiệu ứng cross tại KL=0.1 và riêng hiệu ứng KL khi có cross. Sau đó mới quyết định so 4/50 epoch hoặc bổ sung seed. Chưa nên kết luận cross-training kém chỉ vì so 748 với 780: cặp đó còn khác KL.

Không chạy thêm training và không sửa code. File nguồn được kiểm tra SHA-256 giữ nguyên. Xem comparison.png/pdf, comparison.csv, fe_checkpoints.csv, summary.json và input_hashes.json.
