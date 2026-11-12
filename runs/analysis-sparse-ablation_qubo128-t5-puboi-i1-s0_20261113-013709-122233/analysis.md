# B? sparse DAG so v?i g?c ? QUBO128/t5/PUBOI/instance1/seed0

L?i WinError 5 x?y ra ? utils/logging_utils.py:65, t?i temporary.replace(path), sau khi torch.save ?? ghi file t?m. Windows t? ch?i thay checkpoint ??ch. Traceback kh?ng ?? x?c ??nh nguy?n nh?n c? th? (kh?a file t?m th?i ho?c quy?n file l? c?c kh? n?ng ch?a x?c nh?n).

?? ??c ki?m tra checkpoint.pt: FE=7900/best=888; checkpoint.tmp: FE=8000/best=888. C? hai ??c ???c ??y ??. CSV c? 800 qu?n th? t?i FE=8000. Kh?ng c? DONE/summary v? run d?ng tr??c budget=10000. Gi? nguy?n checkpoint v? log. Runner hi?n kh?ng h? tr? resume: --checkpoint ch? d?ng diagnose-structure.

Baseline ch?nh l? run prior 20261112-202025-915407; ablation l? run 20261113-011503-259482. Config kh?p ngo?i gamma_mode/gamma_fixed, s? tham s? gate v? metadata th?i gian/???ng d?n. C?ng PPO 50 epochs, batch10, rank reward, Adam reset, KL generation, prior cross-training, random order, fixed DAG p=0.05. Kh?ng c? provenance commit ?? ch?ng minh to?n b? source l?ch s? gi?ng nhau.

Run 18:09:18 ??t 914 t?i FE=10000 nh?ng d?ng KL reference=training, n?n kh?ng d?ng l?m baseline kh?p. Posterior trong IDE kh?c cross-training; ch? l? ng? c?nh.

| FE | Gamma=0 | G?c prior | Posterior IDE |
|---:|---:|---:|---:|
| 1000 | 690 | 734 | 654 |
| 2000 | 852 | 816 | 684 |
| 3000 | 874 | 856 | 742 |
| 4000 | 884 | 900 | 742 |
| 5000 | 888 | 906 | 742 |
| 6000 | 888 | 906 | 748 |
| 7000 | 888 | 906 | 748 |
| 8000 | 888 | 906 | 748 |

| Ch? s? t?i FE8000 | Gamma=0 | G?c prior |
|---|---:|---:|
| best | 888 | 906 |
| mean_reward | 887 | 905.4 |
| population_hamming | 0.0015625 | 0.003125 |
| policy_entropy | 0.004247314 | 0.006014757 |
| duplicate_rate | 0.49975 | 0.342125 |
| unique_solutions | 4002 | 5263 |
| grad_norm | 0.0005252415 | 0.0008193137 |
| ppo_exact_kl | 3.989789e-07 | 5.670313e-06 |
| mean_gamma | 0 | 0.5027884 |
| elapsed | 1134.389 | 581.2925 |

B? sparse k?m 18 ?i?m best (kho?ng 1.99% ?i?m s? c?a 906; kh?ng ph?i optimality gap). G?c k?t th?c FE10000 v?n best906. B?n gamma=0 ch?a c? k?t qu? FE10000.

B?n gamma=0 ??t 888 l?n ??u t?i FE4230 r?i ??ng best th?m 3770 FE. G?c ??t 906 t?i FE4610. Hamming l?n ??u d??i 0.01 t?i FE3940 so v?i FE5190 (l?n ch?m ng??ng, kh?ng ph?i ?i?u ki?n li?n t?c).

Trong FE(7000,8000]: gamma=0 ch? th?m 11 nghi?m m?i so v?i 45 ? g?c; 41/100 qu?n th? gamma=0 g?m to?n nghi?m gi?ng nhau so v?i 12/100 ? g?c. Trung b?nh Hamming 0.001403 vs 0.002854; entropy 0.004710 vs 0.008216; grad norm 0.000348 vs 0.000880. Hai run ??u t?p trung m?nh v?o ?t nghi?m; gamma=0 t?p trung s?m h?n, ??t ?i?m th?p h?n. Hamming=0.0015625 t??ng ???ng 0.2 bit kh?c nhau trung b?nh tr?n m?t c?p nghi?m 128 bit.

Gamma=0 tri?t ti?u correction sparse: to?n b? log c? sparse_grad_norm=0 v? sparse_correction_std=0. Mode v?n hybrid, m?ng sparse 143616 tham s? v?n t?n t?i v? forward v?n t?nh. Adjacency DAG kh?ng ?nh h??ng logits; permutation v?n ?nh h??ng dense qua full prefix.

mean_num_edges kho?ng406, dag_hamming kho?ng790 v? changed_fraction=1 ph?n ?nh c?u tr?c v?n ???c sample. Ch?ng kh?ng ch?ng minh ?a d?ng nghi?m X. posterior acceptance=NA v? relabel_time=NA l? gi? tr? c? ch? ??ch c?a cross_training=prior, kh?ng ph?i NaN hay l?i MH.

graph_loss l? score-function surrogate c? th? ?m/d??ng; graph_mode=fixed n?n graph_updates=0 v? graph_grad_norm=0. Loss v?n ???c t?nh ?? log. N? kh?ng ph?i d?u hi?u graph ?ang h?c ho?c nguy?n nh?n l?i l?u file.

reward=rank g?n rank theo th? t? sort k? c? h?a ?i?m. Khi to?n c?ng X, gamma=0, c?c t?n hi?u rank c? th? g?n tri?t ti?u. Policy loss g?n0 kh?ng c? ngh?a objective b?ng0. Gradient/KL nh? c?ng entropy th?p ph? h?p v?i ph?n ph?i b?o h?a.

Elapsed1134.39s vs581.29s kh?ng ?? k?t lu?n t?c ?? v? kh?c th?i ?i?m ch?y/t?i n?n; gamma=0 c?ng ch?a lo?i b? forward sparse.

Trong c?p log n?y, c? sparse gi? ?a d?ng l?u h?n v? ??t best cao h?n. Ch? m?t instance/seed n?n ch?a ?? k?t lu?n t?ng qu?t. So v?i posterior IDE (748 ? FE8000), gamma=0 cao h?n140 ?i?m, nh?ng kh?c c? cross-training n?n kh?ng quy ri?ng cho sparse.

comparison.png/pdf gi?i h?n FE<=8000, mean_reward d?ng rolling mean20 qu?n th?; b?ng l? gi? tr? ch?nh x?c t?i FE. aligned_metrics.csv ch?a d? li?u; sources.json ghi ???ng d?n v? SHA256. Kh?ng s?a source, log ho?c checkpoint nghi?n c?u.
