# So sánh RL-DAG có và không có KL

Ba run KL đã hoàn tất: QUBO 128, t=5, instance 1/2/3, seed 0, 10.000 FE mỗi instance, population 10, 50 epoch, 50.000 generator updates mỗi instance. Chỉ instance 1 có đối chứng PV-DAG không KL với cùng cấu hình. Config khớp ngoài hệ số KL, cách ghi device cuda/cuda:0, đường dẫn và thời điểm chạy.

| Metric instance 1 | Không KL | KL 0.1 |
|---|---:|---:|
| Best cuối (cao hơn tốt hơn) | 708 | 772 |
| Mean population cuối | 573.20 | 597.40 |
| Mean reward của 100 population cuối | 446.25 | 559.93 |
| Trung bình best-so-far qua ngân sách FE | 612.26 | 590.45 |
| Median KL xấp xỉ từ sampled actions | 0.04164 | 0.008689 |
| P95 KL xấp xỉ | 0.34657 | 0.24312 |
| Max KL xấp xỉ | 3.9692 | 3.2343 |
| Median entropy | 0.003474 | 0.003225 |
| Median population Hamming | 0.04896 | 0.01823 |
| Số lần mean reward giảm hơn 100 giữa hai population liên tiếp | 8 | 4 |

Best tăng 64 điểm (9.04%), mean reward của 100 population cuối tăng 113.67 điểm. Median KL xấp xỉ giảm khoảng 79.13%, nhưng vẫn có spike lớn. Entropy vẫn thấp và Hamming diversity giảm: penalty bám policy cũ không đồng nghĩa với duy trì exploration.

KL học chậm hơn ở giữa ngân sách: best tại 2.000 FE là 438 so với 506; tại 5.000 FE là 588 so với 658. Trung bình best-so-far xuyên ngân sách cũng thấp hơn, dù kết quả cuối tốt hơn.

Exact old||new KL của run mới: median 0.01231, P95 0.24654, max 3.82245. Run cũ không lưu exact KL; không được so exact KL mới với metric xấp xỉ cũ như cùng một đại lượng. Hệ số cố định là soft penalty, không phải giới hạn cứng cho KL.

Best của ba run mới: instance 1 = 772, instance 2 = 805, instance 3 = 708; trung bình 761.67. Chưa có PV-DAG không KL 50 epoch cho instance 2 và 3. Các run shared-v1 cũ thay đổi cả kiến trúc và graph learning nên không tách được hiệu ứng KL.

Run PV-DAG không KL 4 epoch tại instance 1 đạt best 822 và mean cuối 815.20, vẫn cao hơn run KL 50 epoch. Số update khác nhau (4.000 và 50.000), nên đây chỉ là mốc tham khảo, không phải ablation KL.

Kết luận: có tín hiệu cải thiện final best và giảm drift điển hình trên cặp instance 1/seed 0, nhưng chưa đủ kết luận cải thiện ổn định trên nhiều instance/seed. Muốn tách hiệu ứng KL trên 3 instance, cần chạy lại cùng command với --ppo-kl-coef 0 và giữ nguyên tất cả tham số khác. Phân tích này không chạy thêm training hay objective evaluation.

Artifacts: kl_comparison.png/pdf, run_statistics.csv, fe_comparison.csv, summary.json, input_hashes.json. File nguồn được giữ nguyên.
