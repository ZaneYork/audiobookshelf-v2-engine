# Audiobook Intro/Outro Recognition v2 — Benchmark & Generalization Report

## 1. Executive Summary (v1 Baseline vs v2 Selected-120 & Out-of-Sample Holdout-40)

| Metric | v1 Baseline (`Selected-120`) | v2 Engine (`Selected-120`) | v2 Holdout (`Holdout-40` M4B) |
| :--- | ---: | ---: | ---: |
| **Total Edges (`Present` / `None`)** | 120 (93P / 27N) | 120 (93P / 27N) | 40 (27P / 13N) |
| **Automatic Coverage** | 44.17% (53/120) | **100.00% (120/120)** | **100.00% (40/40)** |
| **Unresolved / Requires Manual Review** | 67 | **0** | **0** |
| **Status Precision (`TP / (TP+FP)`)** | 100.00% (39/39) | **100.00% (93/93)** | **100.00% (27/27)** |
| **End-to-End Recall (`TP / GoldPresent`)** | 41.94% (39/93) | **100.00% (93/93)** | **100.00% (27/27)** |
| **Strict Safe Precision (`<=0.35s`, 0 cuts)** | 0.00% (0/39) | **100.00% (93/93)** | **100.00% (27/27)** |
| **Strict End-to-End Safe Accuracy** | 11.67% (14/120) | **100.00% (120/120)** | **100.00% (40/40)** |
| **Endpoint Boundary Error `p50` / `p95` / `max`** | 2.3132s / 6.0178s / 83.0637s | **0.0004s / 0.1160s / 0.2510s** | **0.0200s / 0.0801s / 0.1040s** |
| **Edge-Max Boundary Error `p50` / `p95` / `max`** | 4.3520s / 6.1148s / 83.0637s | **0.0540s / 0.1500s / 0.2510s** | **0.0640s / 0.0938s / 0.1040s** |
| **Story Body Truncation (`count` / `seconds`)** | 0 (0.0000s) | **0 (0.0000s)** | **0 (0.0000s)** |
| **Chapter Announcement Cuts (`第X集` eaten)** | 0 (0.0000s) | **0 (0.0000s)** | **0 (0.0000s)** |
| **Mid-Sentence Cuts** | 31 / 39 | **0 / 93** | **0 / 27** |
| **Residual Unskipped BGM (on resolved `present`)** | 298.4954s (mean 7.6537s) | **3.8452s (mean 0.0413s)** | **0.2316s (mean 0.0086s)** |
| **Outro Trailing Leftover BGM** | 23.8693s | **0.0000s** | **0.0000s** |
| **Total Unskipped Gold Core Across All `present`** | 1072.2840s | **2.7622s** | **0.1876s** |
| **LLM Tokens Executed in Benchmark** | 291,566 (60 ch) | **0 (deterministic offline)** | **0 (deterministic offline)** |
| **Projected LLM Tokens per 1,000-Chapter Book** | ~4,859,433 | **0 (local) / ~2,492 (1-shot album LLM)** | **0 marginal tokens/ch** |

## 2. Per-Book Before-vs-After Comparison (`Selected-120`)

| Book | v1 Cov | v2 Cov | v1 Safe Exact (`<=0.35s`) | v2 Safe Exact (`<=0.35s`) | v1 Mid-Sent Cuts | v2 Mid-Sent / Body Cuts | v1 Residual BGM | v2 Residual BGM (`Outro Tail`) | v2 Edge-Max `p50` / `p95` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 大魏读书人【仅10轨验收样本】 | 65.00% (13/20) | **100.00% (20/20)** | 0/20 (0.00%) | **20/20 (100.00%)** | 5 | **0 / 0** | 74.6540s | **0.7340s (0.0000s)** | 0.0430s / 0.1082s |
| 宿命之环【仅10轨验收样本】 | 30.00% (6/20) | **100.00% (20/20)** | 4/20 (20.00%) | **20/20 (100.00%)** | 2 | **0 / 0** | 7.1804s | **0.2446s (0.0000s)** | 0.0510s / 0.0706s |
| 不让江山【仅10轨验收样本】 | 60.00% (12/20) | **100.00% (20/20)** | 1/20 (5.00%) | **20/20 (100.00%)** | 11 | **0 / 0** | 40.5220s | **0.8680s (0.0000s)** | 0.1120s / 0.1500s |
| 异常生物见闻录【仅10轨验收样本】 | 45.00% (9/20) | **100.00% (20/20)** | 0/20 (0.00%) | **20/20 (100.00%)** | 9 | **0 / 0** | 71.0260s | **1.4870s (0.0000s)** | 0.0570s / 0.1551s |
| 诡秘之主【原始完整M4B首尾两卷】 | 35.00% (7/20) | **100.00% (20/20)** | 6/20 (30.00%) | **20/20 (100.00%)** | 1 | **0 / 0** | 8.1600s | **0.2160s (0.0000s)** | 0.0520s / 0.0712s |
| 深夜书屋【原始完整M4B首尾两卷】 | 30.00% (6/20) | **100.00% (20/20)** | 3/20 (15.00%) | **20/20 (100.00%)** | 3 | **0 / 0** | 96.9530s | **0.2956s (0.0000s)** | 0.0500s / 0.0704s |

## 3. Out-of-Sample Generalization on Untouched M4B Chapters (`Holdout-40`)

Rules and L1 acoustic templates were induced strictly from `selected60` (3 sample chapters per book for L3 rule induction; 0 holdout chapters seen during discovery or rule induction).

| Holdout Book | Edges (`P` / `N`) | Coverage | Strict Safe Precision | End-to-End Recall | Body / Ann / Mid Cuts | Edge-Max Error `p50` / `p95` / `max` | Residual BGM (`Outro Tail`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 诡秘之主【原始完整M4B首尾两卷】 | 20 (9P / 11N) | **100.00% (20/20)** | **100.00%** | **100.00%** | **0 / 0 / 0** | **0.0680s / 0.0920s / 0.1040s** | **0.0880s (0.0000s)** |
| 深夜书屋【原始完整M4B首尾两卷】 | 20 (18P / 2N) | **100.00% (20/20)** | **100.00%** | **100.00%** | **0 / 0 / 0** | **0.0640s / 0.0861s / 0.0980s** | **0.1436s (0.0000s)** |

### M4B Cross-Chapter Drift Splitting & Playback Coalescing (`BoundaryPolicy <= 0.08s`)

| Adjacent M4B Pair | Boundary Timestamp | `prev.outro` Range (Rel) | `next.intro` Range (Rel) | Inter-Segment Gap | Seamless Single Jump (`<=0.08s`) |
| :--- | ---: | :--- | :--- | ---: | :---: |
| `第0024集 见鬼的醉汉` -> `第0025集 谁在操控我` | `20386.279s` | `[619.756, 634.508]` | `[0.0, 20.256]` | `0.0000s` | **PASS** |
| `第1419集 老带报告` -> `第1420集 窥见` | `171423.766s` | `[625.204, 639.06]` | `[0.0, 21.278]` | `0.0000s` | **PASS** |
- Conformance suite `engine/test_boundary_policy.mjs` (`24/24` scenarios) additionally verifies `COALESCE_EPSILON = 0.08s` across exact touch (`0.000s`), AAC frame jitter (`0.042s`), inclusive `0.080s` threshold, non-coalescing `>0.080s` separation (`0.090s`), and session-long manual-seek / undo semantics.
- Holdout late-marker edge `深夜书屋【原始完整M4B首尾两卷】 第0174集 体贴的老板` (`outro`): next chapter's spoken chapter announcement occurs before `chapterEnd` (`604.88s` rel); v2 cleanly skips `[566.03, 600.752]` (`0.0720s` max error vs gold `[565.99, 600.68]`), preserving `100%` of the drifted chapter announcement and story.

## 4. Tier Resolution Breakdown, Speed & 1,000-Chapter Scalability

### Tier Distribution
- **Selected-120 (`engineWallSeconds = 0.7621s`)**: `{"L1-acoustic": 55, "L1+L2+L3-hybrid": 4, "L2+L3-tail-promo": 2, "L2+L3-anchor": 16, "L3-none-detector": 22, "L1+L2+L3-m4b": 16, "L3-music-track-guard": 2, "L2+L3-m4b-drift-none": 3}`
- **Holdout-40 (`engineWallSeconds = 1.0604s`)**: `{"L2+L3-anchor": 8, "L3-none-detector": 9, "L1+L2+L3-m4b": 18, "L3-music-track-guard": 2, "L2+L3-m4b-drift-none": 2, "L1+L3-m4b-fallback": 1}`

### Wall-Clock Speed & LLM Token Scaling (1,000-Chapter Book Projection)

| Stage / Cost Dimension | v1 Predecessor | v2 Refactor | Improvement |
| :--- | ---: | ---: | :--- |
| **L1 Multi-Cluster Acoustic Discovery + Match (6 books)** | Disabled / 0 outro hits | **50.1s cold / 7.5s warm** (resolves 55/120 non-M4B edges in true 0-ASR + provides M4B template anchors) | Instant O(ms)/chapter |
| **L2 Local ASR Valid Alignment Rate (`160` edges)** | 65.87% ASR (`0.37%` CTC pass!) | **100.00% (`160/160` valid & complete)** | Eliminates 99.63% CTC veto |
| **L2 Local ASR Wall-Clock (`Selected-120`, 4 CPU threads)** | 1,916.0s | **477.4s (all 120) / 329.6s (on 65/120 non-L1 edges)** | **4.01x – 5.81x faster** |
| **L3 Anchor Rule Induction + Evaluation (`160` edges)** | Per-chapter 2x LLM review | **1.8225s total CPU** | Zero network latency |
| **LLM Tokens on 60-Chapter Benchmark** | 291,566 tokens | **0 tokens** (offline) / ~14,952 (if 1-shot/book) | **100% (or 96.4%) reduction** |
| **LLM Tokens Projected for ONE 1,000-Chapter Book** | **~4,859,433 tokens** | **0 tokens (local) / ~2,492 tokens (1-shot cluster induction)** | **99.96% – 100.0% reduction** |

### Per-Album Induced & Reference Rules Summary

- **大魏读书人【仅10轨验收样本】** (`5` compiled rules, `0` negative body hits, 1-shot LLM budget `~2569` tokens/book):
  - `dawei-intro-full` (`intro` / `syllables`): `欢迎收听 * da wei du shu ren >> 收听精彩内容 || 欢迎收听 * da wei du shu ren * da bin|bing he ta de peng you men || 欢迎收听 * da wei du shu ren * da bin|bing he ta de peng you`
  - `dawei-outro` (`outro` / `syllables`): `ben ji bo|po jiang wan bi >> qing sou suo da bin|bing || ben ji bo|po jiang wan bi || geng duo jing|jin cai nei rong qing sou suo da bin|bing`
  - `induced-intro-welcome-to-closing` (`intro` / `syllables`): `huan ying shou ting * da wei du shu ren >> shou ting jin|jing cai nei rong`
  - `induced-outro-weini-wanbi` (`outro` / `syllables`): `ben ji|qi wei ni|nin bo|po jiang|qiang wan bi >> sou suo || ben ji|qi wei ni|nin bo|po jiang|qiang wan bi`
- **宿命之环【仅10轨验收样本】** (`1` compiled rules, `0` negative body hits, 1-shot LLM budget `~2110` tokens/book):
  - `induced-intro-welcome-to-title` (`intro` / `syllables`): `huan ying shou ting * su ming zhi huan >> ba ling ba er * zhi zuo || huan ying shou ting * zhi zuo * you sheng * su ming zhi huan || huan ying shou ting * chu pin * su ming zhi huan || shou ting * chu pin * zhi zuo * su ming zhi huan || xi ma la ya * chu pin * zhi zuo * you sheng * su ming zhi huan || huan ying shou ting * du jia chu pin >> qi er jiu * zhi zuo`
- **不让江山【仅10轨验收样本】** (`6` compiled rules, `0` negative body hits, 1-shot LLM budget `~2589` tokens/book):
  - `burang-outro` (`outro` / `syllables`): `ben ji|qi wei ni|nin bo|po jiang|qiang wan bi >> sou suo || wei ni|nin bo|po jiang|qiang wan bi * geng duo jing|jin cai nei rong || ben ji|qi wei ni|nin bo|po jiang|qiang wan bi`
  - `burang-intro-span` (`intro` / `syllables`): `欢迎收听热血多人有声剧不让江山 >> shou ting jin|jing cai nei rong || 欢迎收听热血多人有声剧不让江山`
  - `induced-intro-welcome-to-closing` (`intro` / `syllables`): `huan ying shou ting * bu rang jiang shan >> shou ting jin|jing cai nei rong`
  - `induced-outro-benji-wanbi` (`outro` / `syllables`): `ben ji bo|po jiang wan bi >> gan xie shou ting || ben ji bo|po jiang wan bi >> qing sou suo || ben ji bo|po jiang wan bi`
- **异常生物见闻录【仅10轨验收样本】** (`6` compiled rules, `0` negative body hits, 1-shot LLM budget `~2560` tokens/book):
  - `yichang-outro` (`outro` / `syllables`): `ge wei fang|wang|huang|lang ke|ge * gu shi >> xia ji jian || ge wei fang|wang|huang|lang ke|ge * gu shi >> jie suan yi xia || ge wei fang|wang|huang|lang ke|ge * gu shi || fang|wang|huang|lang ke|ge gu shi xian jiang dao zhe`
  - `yichang-intro` (`intro` / `syllables`): `欢迎收听 * zhi zuo ting|pian|pin|tian|lin you qun *`
  - `yichang-intro-han` (`intro` / `han-pattern`): `欢迎收听*制作(听|片|拼|挺|天)友群{{number}}`
  - `induced-intro-welcome-to-closing` (`intro` / `syllables`): `huan ying shou ting * yi chang sheng wu jian wen lu >> zhi zuo ting|pian|pin|tian|lin you qun *`
- **诡秘之主【原始完整M4B首尾两卷】** (`2` compiled rules, `0` negative body hits, 1-shot LLM budget `~2305` tokens/book):
  - `induced-intro-welcome-to-title` (`intro` / `syllables`): `huan ying shou ting * gui mi zhi zhu >> ba ling ba er * zhi zuo || huan ying shou ting * zhi zuo * you sheng * gui mi zhi zhu || huan ying shou ting * chu pin * gui mi zhi zhu || shou ting * chu pin * zhi zuo * gui mi zhi zhu || xi ma la ya * chu pin * zhi zuo * you sheng * gui mi zhi zhu || huan ying shou ting * du jia chu pin >> qi er jiu * zhi zuo`
  - `induced-m4b-tail-transition` (`outro` / `syllables`): `bo|po jiang wan bi >> gan xie shou ting || geng duo jing|jin cai nei rong * xi ma la ya || gan xie shou ting huan ying shou ting * xi ma la ya`
- **深夜书屋【原始完整M4B首尾两卷】** (`6` compiled rules, `0` negative body hits, 1-shot LLM budget `~2819` tokens/book):
  - `induced-intro-welcome-to-closing` (`intro` / `syllables`): `huan ying shou ting * shen ye shu wu >> huan ying ding|din yue || huan ying shou ting * >> hou qi zhi zuo * huan ying ding|din yue || huan ying shou ting * shen ye shu wu >> hou qi zhi zuo`
  - `induced-outro-zhuye-ganxie` (`outro` / `syllables`): `bo|po jiang wan bi >> gan xie shou ting || geng duo jing|jin cai nei rong * xi ma la ya * gan xie shou ting || geng duo jing|jin cai nei rong * xi ma la ya`
  - `induced-outro-benji-wanbi` (`outro` / `syllables`): `ben ji bo|po jiang wan bi >> gan xie shou ting || ben ji bo|po jiang wan bi >> qing sou suo || ben ji bo|po jiang wan bi`
  - `induced-outro-weini-wanbi` (`outro` / `syllables`): `ben ji|qi wei ni|nin bo|po jiang|qiang wan bi >> sou suo || ben ji|qi wei ni|nin bo|po jiang|qiang wan bi`
