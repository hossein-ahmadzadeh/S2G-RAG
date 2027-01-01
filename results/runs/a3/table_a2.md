Table A2, the 1000 test questions of Task 1 (HotpotQA). bm25 = Task 1. Differences: mode minus bm25, paired 95% bootstrap interval (10,000 resamples, seed 0).

| Mode | EM | F1 | Correct retrieval | EM diff vs bm25 | F1 diff vs bm25 | Correct retrieval diff vs bm25 |
|---|---|---|---|---|---|---|
| bm25 | 44.0 | 56.6 | 61.2 | | | |
| e5 | 40.9 | 53.0 | 63.4 | [-5.6, -0.7] | [-6.1, -1.1] | [-1.1, 5.4] |
| hybrid | 44.0 | 56.0 | 70.6 | [-2.2, 2.2] | [-2.8, 1.5] | [6.8, 12.0] |

Where the differences come from, question by question:

| Mode | EM when all gold pages seen | EM when not | Right only here / only with bm25 (McNemar p) | All gold pages seen only here / only with bm25 (McNemar p) |
|---|---|---|---|---|
| bm25 | 54.2 (612 q) | 27.8 (388 q) | | |
| e5 | 53.2 (634 q) | 19.7 (366 q) | 64 / 95 (0.017) | 156 / 134 (0.217) |
| hybrid | 52.7 (706 q) | 23.1 (294 q) | 64 / 64 (1.000) | 139 / 45 (0.000) |

EM in 4 groups of questions, by where every gold page was seen (here, with bm25). EM diff: mean and paired 95% bootstrap interval, in points.

| Mode | All gold pages seen | Questions | EM here | EM with bm25 | EM diff vs bm25 |
|---|---|---|---|---|---|
| e5 | only here | 156 | 49.4 | 34.0 | 15.4 [9.6, 21.8] |
| e5 | both | 478 | 54.4 | 58.6 | -4.2 [-7.7, -0.8] |
| e5 | only with bm25 | 134 | 20.1 | 38.8 | -18.7 [-26.1, -11.2] |
| e5 | neither | 232 | 19.4 | 23.7 | -4.3 [-8.6, 0.0] |
| hybrid | only here | 139 | 50.4 | 33.8 | 16.5 [10.1, 23.0] |
| hybrid | both | 567 | 53.3 | 56.3 | -3.0 [-6.0, 0.0] |
| hybrid | only with bm25 | 45 | 13.3 | 28.9 | -15.6 [-28.9, -2.2] |
| hybrid | neither | 249 | 24.9 | 24.5 | 0.4 [-2.8, 4.0] |

The cost of each mode. ms per search: the mean time of one search on the server (bm25: A2's run of the 1,000 questions, the same machine in another session). s per question: the whole loop. RAM: the run of 16 questions per mode; while answering = once the models and the index are loaded; the most = while the models load.

| Mode | Searches | ms per search | s per question | RAM while answering (GiB) | Most RAM in the run (GiB) |
|---|---|---|---|---|---|
| bm25 | 2321 | 20.6 | 11.0 | 7.7 | 10.6 |
| e5 | 2343 | 89.2 | 11.2 | 10.4 | 11.2 |
| hybrid | 2242 | 116.3 | 10.9 | 10.3 | 10.4 |
