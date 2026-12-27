# B0 pilot (B1): 50 HotpotQA train questions

Run: Kaggle s2g-run, 50 HotpotQA train questions (judge train + validation questions dropped: 2,490), `--split train --judge_samples 4 --judge_temperature 0.8`, released judge, commit f3e1b12, 0.48 h. EM 52.0, F1 63.99.

## B0.1: mixed decisions

A decision is one judge call: the greedy answer + 4 samples = 5 votes. Mixed = the votes disagree, so with any oracle label at least one vote is right and one is wrong.

- Decisions: 145 (50 questions). Mixed: **34 = 23.4%** (need at least 10%). Questions with at least one mixed decision: 21 of 50.
- Without turn 0 (empty evidence, never mixed, and a search is forced anyway): 34 of 95 = 35.8%.
- Votes "sufficient" out of 5: 0 → 83, 1 → 15, 2 → 8, 3 → 3, 4 → 8, 5 → 28. Unparseable samples: 1 of 580.
- Conclusion: temperature 0.8 with 4 samples is enough; no change needed.

## B0.2: 20 decisions checked by hand

Chosen: decisions where both gold pages are in the evidence (sentences picked from both), one per question, mixed ones first (30 such decisions, 24 questions; the first 20 are below). Question: is the evidence really enough to answer?

| # | Question (short) | Gold answer | Turn | Votes sufficient | Greedy | Hand check (Anahita) | Second reading | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | The American Pre-Code comedy film featuring an American actress, dancer, and singer, wi... | 1932 | 3 | 1/5 | not | not enough | not enough | the film's year and "pre-Code" are missing; Hat Check Girl only gives the cast |
| 2 | Approximately what percentage of the global population is made up of the ethnic group P... | 17% | 1 | 2/5 | not | not enough | enough | the evidence says the cartoon was made to improve relations between the Han Chinese and the Uighurs, so which group the question means is not clear; the 17% is the Han Chinese figure |
| 3 | Prince William, Duke of Gloucester and Prince George of Denmark, were eventually monarc... | Great Britain | 2 | 1/5 | not | enough | enough | Anne was later Queen; George was husband of Queen Anne, who reigned over Great Britain |
| 4 | Who performed the lead single on the album Friends in Low Places, No Fences, that reach... | Garth Brooks | 3 | 3/5 | sufficient | enough | enough | Garth Brooks, lead single from No Fences |
| 5 | What type of species is a Boreo-arctic Montane species found in the most northerly of t... | beetle | 1 | 4/5 | sufficient | not enough | not enough | nothing says Carabus glabratus is a beetle |
| 6 | The John Messer Barn is a historic structure within the Great Smoky Mountains National ... | Cataloochee | 1 | 4/5 | sufficient | not enough | not enough | nothing says Cataloochee has a (different) Messer Barn; the valley is only described |
| 7 | In between Memphis International Airport and Southwest Georgia Regional Airport which o... | Memphis International Airport | 2 | 4/5 | sufficient | enough | enough | Memphis airport is in Shelby County, Tennessee |
| 8 | What comic book published the female superhero created by J. H. Williams III? | DC Comics | 2 | 4/5 | sufficient | enough | enough | Williams worked on Batwoman; Batwoman is published by DC Comics ("created by" not stated, but answerable) |
| 9 | Fast Cars, Danger, Fire and Knives includes guest appearances from which hip hop record... | Jaime Meline | 2 | 5/5 | sufficient | enough | enough | El-P = Jaime Meline, record executive, guest on the album |
| 10 | El Nuevo Cojo and Golf Magazine are both special interest publications but which one is... | Golf Magazine | 2 | 5/5 | sufficient | enough | enough | Golf Magazine is owned by Time Inc. |
| 11 | what is the connection between Peter O'Meara and Norman Dike? | Band of Brothers | 1 | 5/5 | sufficient | enough | enough | O'Meara played Dike in Band of Brothers |
| 12 | Which publishing company has published Bizarre and a sister publication devoted to the ... | Dennis Publishing | 1 | 5/5 | sufficient | enough | enough | Bizarre was published by Dennis Publishing, sister of Fortean Times |
| 13 | South Korean actor Kim Yool-ho starred in what 2016 movie directed by Yeon Sang-ho Yeon... | Train to Busan | 1 | 5/5 | sufficient | enough | enough | Kim Yool-ho was in Train to Busan |
| 14 | Are Wenling and Xinzheng both in China? | yes | 2 | 5/5 | sufficient | enough | enough | both cities are in China |
| 15 | Axle Whitehead was a part of an American comedy-drama television series that is a remak... | Chicago | 1 | 5/5 | sufficient | enough | enough | Shameless (U.S.) is set in Chicago |
| 16 | Norbert Holm was arrested and later demoted because of his Chief of Operations associat... | the Desert Fox | 2 | 5/5 | sufficient | enough | enough | Holm's association with Rommel; Rommel = the Desert Fox |
| 17 | How many German scientists, engineers, and technicians, were recruited in post-Nazi Ger... | more than 1,600 | 1 | 5/5 | sufficient | enough | enough | Operation Paperclip: more than 1,600 |
| 18 | St James Street appears as a segment of Whitecross Street on the 1610 map of the Monmou... | Stuart period | 2 | 5/5 | sufficient | enough | enough | John Speed, best known mapmaker of the Stuart period |
| 19 | Anti-Semetism in the 21st Century: The Resurgence was hosted by a journalist and writer... | PBS NewsHour | 2 | 5/5 | sufficient | enough | enough | Judy Woodruff hosted it and anchors PBS NewsHour |
| 20 | Marion is approximately 50 mi north of a city that is the third-most populous what in t... | state capital | 4 | 0/5 | not | enough | enough | Marion is 50 mi north of Columbus, the third-most populous state capital |

- Hand check (Anahita): really enough in **16 of 20**. The gold page is there but a needed fact is not in 4: #1, #5, #6 (the sentence with the fact is missing) and #2 (the evidence does not say which of the two groups is meant).
- A second reading agreed on 19 of 20; it rated #2 as enough.
- So the page rule ("enough" when every gold page is in the evidence) gives a wrong label in 4 of these 20 decisions (20%). Decision (Hossein): B1 labels use the strict rule ("enough" only if a supporting sentence from each gold page is in the evidence), with the page rule kept as a second column.
- Decision (Hossein): keep temperature 0.8 and 4 samples.

Files here: `result.json`, `log.txt`, `timing.jsonl`, `run_meta.jsonl`, `predictions.csv.gz`, `judge_log.jsonl.gz` (the 5 votes and the evidence of every decision), `kaggle_notebook.log`. The Kaggle experiment name was `hotpotqa_s2g_bm25_n50_t4_k6_train+s4t0.8`.
