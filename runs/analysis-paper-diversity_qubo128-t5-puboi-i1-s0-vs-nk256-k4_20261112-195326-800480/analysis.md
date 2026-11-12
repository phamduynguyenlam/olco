# Ước lượng diversity theo paper RL-EDA

Nguồn: Black-Box Combinatorial Optimization with Order-Invariant Reinforcement Learning, PDF do người dùng cung cấp. Section 4.1, trang 7, định nghĩa Figure 2b (trang 8) là mean Hamming distance giữa các nghiệm trong population và nghiệm tốt nhất tìm được trong trajectory. Đây KHÔNG phải pairwise Hamming giữa hai nghiệm trong population. Thí nghiệm Figure 2 dùng NK256 K=4, trung bình 100 independent runs.

## Đọc xấp xỉ Figure 2b

Đường xanh lá (sigma,sigma)-RL-EDA:

| FE | Mean distance tới best (bit, đọc xấp xỉ) | Chuẩn hóa theo n=256 |
|---|---:|---:|
| 2000 | 110–120 | 43–47% |
| 4000 | 70–85 | 27–33% |
| 6000 | 15–25 | 6–10% |
| 10000 | 0–2 | 0–0.8% |

Các khoảng trên là ước lượng bằng mắt từ hình, không phải số liệu bảng hay digitization chính xác. Paper nêu đường xanh hội tụ và khoảng cách tiến gần 0; các đường còn diversity cao không nhất thiết có fitness tốt hơn. Appendix L, trang 30, nhận xét QUBO thường đạt best sau khoảng 3000–4000 evaluations rồi chững, khác động lực NK/NK3. Không được dùng tốc độ hội tụ của NK256 như chuẩn bắt buộc cho QUBO128.

## RL-DAG hiện tại

Run prior/generation-denominator, QUBO128 type 5, instance 1, seed 0. Log pairwise Hamming trung bình 100 population cuối là 0.0052517, tương đương 0.6722 bit/cặp nghiệm. Chỉ số này khác định nghĩa trong Figure 2b.

Để so sát định nghĩa hơn, một probe chỉ đọc đã freeze checkpoint cuối (FE10000, best=914), lấy 1024 nghiệm với seed=12345 và các structure được lấy từ prior. Không gọi objective và không optimizer update. Mean Hamming tới best solution đã lưu = 1.17871 bit/128, chuẩn hóa 0.00920868 (0.921%). Sampling SE = 0.01732 bit; khoảng 95% xấp xỉ [1.14476,1.21266] chỉ biểu diễn bất định lấy mẫu từ checkpoint này, không phải bất định giữa các training seeds. Pairwise Hamming trên probe = 0.0041521, tương đương 0.53147 bit/cặp. Hai đại lượng khác nhau vì best lưu trong archive không nhất thiết là bitwise-majority genotype của phân phối hiện tại; nhiều genotype cũng có thể có chất lượng gần nhau.

## Diễn giải

Cuối budget, cả RL-DAG mới và đường RL-EDA tốt nhất trong paper đều tập trung rất mạnh vào một vùng nghiệm. Không có bằng chứng từ Figure 2b rằng RL-EDA luôn giữ diversity cao đến cuối, hoặc rằng RL-DAG hiện tại ít diversity hơn RL-EDA. Theo chuẩn hóa, RL-DAG còn khoảng 0.9% khoảng cách tới best, cùng bậc nhỏ với vùng cuối của đường xanh trong hình, nhưng không đủ độ chính xác hay protocol tương đồng để xếp hạng.

RL-DAG QUBO128 đã có pairwise Hamming 0.00625 tại FE3000, cho thấy tập trung sớm. Paper cũng mô tả hội tụ QUBO sau 3000–4000 FE, nên điều đó không tự nó bất thường. Muốn so định lượng đúng QUBO128 type5, cần chạy baseline cùng instance/seeds với metric distance-to-best và pairwise Hamming được ghi đồng thời; paper không cung cấp đường diversity QUBO128 type5 tương ứng.

Không chạy lại optimization. Checkpoint và PDF nguồn được giữ nguyên. Figure excerpt, estimates.json và input_hashes.json được lưu để kiểm tra lại.
