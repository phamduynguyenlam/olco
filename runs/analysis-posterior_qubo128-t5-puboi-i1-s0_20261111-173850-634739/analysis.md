# Phân tích run posterior reuse: instance 1, seed 0

Run hoàn tất 10.000 FE, 1.000 population, B=10, 50 PPO epoch/population, 50.000 generator updates. Rank reward, no baseline, reset Adam, KL coefficient 1.0. Chỉ tìm thấy một run posterior hoàn tất trong sweep này tại thời điểm đọc; chưa có log posterior instance 2/3.

## Kết quả

Best cuối 748; lần đầu đạt ở FE 5.930, sau đó 4.070 FE không cải thiện best. Mean population cuối 555.6. Mean reward của 100 population cuối 486.62, độ lệch chuẩn 66.84; khoảng 276.4–597.0. Có 6 nghiệm trùng trong 10.000 lượt query; objective_evaluations vẫn đúng 10.000.

Best tại FE 500/1000/2000/3000/5000/8000/10000: 516/654/684/742/742/748/748. Quá trình tiến bộ chủ yếu trong 3.000 FE đầu, sau đó gần như plateau.

Đối chứng rank/reset Adam/50 epoch trước đó dùng KL 0.1, không cross-training: best 780, mean cuối 598.6, mean reward 100 population cuối 384.37, thời gian 972.28 giây. Run posterior mới có best thấp hơn 32 điểm (-4.10%), nhưng late population mean cao hơn 102.26 (+26.60%). Trung bình best-so-far xuyên FE tăng nhẹ từ 702.862 lên 711.920. Không thể kết luận tác động riêng của reuse vì đồng thời tăng KL 0.1 lên 1.0; KL cũng được đo trên hai tập training contexts khác nhau.

Run RL-DAG raw/4 epoch cũ: best 822, late mean 815.07. RL-EDA instance 1 seed 0: 4 epoch best 918; 50 epoch best 950. Đây là các mốc tham khảo khác thuật toán/cấu hình, không phải ablation của posterior reuse.

## Posterior transitions

Acceptance trung bình: adjacent swap 96.57%, DAG block 97.71%, global 0.5418%. Global acceptance 1.000 FE đầu là 4.88%, nhưng giai đoạn FE 5.000–8.000 chỉ 0.024%; 100 population cuối là 0.036% (18 accepted / 50.000 proposals). Có 782/1000 population không chấp nhận bất kỳ global proposal nào; trong 100 population cuối có 93 population như vậy.

perm_changed_fraction, dag_changed_fraction và joint_changed_fraction đều bằng 1 trên mọi population; DAG Hamming trung bình 436.35 entries. Reuse thực sự thay đổi representation; tuy nhiên tỷ lệ changed chỉ kiểm tra khác ít nhất một vị trí/cạnh. Nó không đo khoảng cách permutation, số state duy nhất, ESS, hay khả năng trộn toàn cục.

Khi không có accepted global move, mỗi chain chỉ thực hiện tối đa 4*50=200 adjacent swaps, so với 128*127/2=8.128 cặp biến. Đây là giới hạn đường đi bằng adjacent swaps, không phải phép đo mixing thực nghiệm. Acceptance local cao có thể phản ánh các perturbation nhỏ; không chứng minh posterior khám phá rộng hoặc gradient variance đã giảm. Các epoch trong một chain có tương quan, không phải 500 observation độc lập.

## Drift, exploration và runtime

Median exact KL 0.01354, max 0.02187; median clip fraction 13.59%. Không còn các spike KL cực lớn như run raw trước đây. So với rank/no-cross/KL0.1, exact KL thấp hơn, nhưng không tách được ảnh hưởng của hệ số KL mạnh hơn và việc đổi context.

Entropy trung bình 100 population cuối 0.26154, Hamming diversity 0.25772: policy chưa collapse thành một nghiệm. Nhưng diversity tương đối cao đi cùng mean reward còn thấp và best bị plateau; có khả năng vẫn thiếu exploitation/credit assignment hiệu quả. Không đủ dữ liệu để quy nguyên nhân cho một thành phần. Mean gamma cuối 0.373; sparse correction/dense norm ratio trung bình 100 population cuối khoảng 0.204, nên không thể nói sparse branch đã tắt.

Tổng elapsed trong CSV 4.042,15 giây (~67,37 phút); summary DONE 4.043,79 giây. Tổng relabel_time 2.400,52 giây (~40 phút), chiếm 59,39% CSV elapsed. Toàn run có 3,5 triệu proposed latent states: 2 triệu permutation, 1 triệu DAG block, 0,5 triệu global, ngoài likelihood cache và old-reference recomputations. FE không tăng nhưng compute tăng đáng kể. Wall time gấp khoảng 4,16 lần run rank/no-cross trước đó; phần so sánh giữa hai lượt chạy vẫn chịu ảnh hưởng trạng thái máy. Riêng thời gian MH đo trong chính run là bằng chứng trực tiếp về overhead.

## Việc nên kiểm tra tiếp

1. Đối chứng ưu tiên: cùng rank/reset/50 epoch/KL=1, đổi duy nhất cross_training=none. Hiện chưa có run đó để tách tác động reuse.
2. Giữ posterior/KL=1, so 4 với 50 epoch để đo lợi ích trên mỗi FE và mỗi giây. Các kernel đã đúng phân phối bất biến không bảo đảm cải thiện optimizer sau nhiều PPO updates.
3. Thêm Kendall/inversion distance, global accepted counts, unique posterior states hoặc autocorrelation; không dùng joint_changed_fraction=1 làm bằng chứng mixing tốt.
4. Sau ablation, thử giảm/tắt global proposals vì cuối run phần lớn bị từ chối; cần giữ kernel đúng, không ép acceptance. Nếu cần global mixing, thiết kế proposal mới rồi kiểm tra invariance/detailed balance lại.
5. Tối ưu likelihood có cache/recompute affected conditionals chỉ sau khi profile và kiểm tra tương đương; hiện full likelihood ưu tiên correctness.

Không sửa thuật toán, không chạy thêm training hay objective evaluation. Nguồn log được giữ nguyên và kiểm tra SHA-256. Xem comparison.csv, fe_checkpoints.csv, summary.json, input_hashes.json và posterior_diagnostics.png/pdf.
