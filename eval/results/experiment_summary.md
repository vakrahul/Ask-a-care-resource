# Evaluation Results & Controlled Experiment (Configs A, B, and C)

## 1. Experiment Comparison (`N = 32`: 17 Factual, 8 Stressed/Code-Mixed, 7 Unanswerable)

| Metric | Config A: Dense-Only (`k=4`) | Config B: Hybrid RRF (`k=4, cap=2`) | Config C: Tuned Hybrid (`k=6, cap=3`) |
| :--- | --: | --: | --: |
| **Recall@k (Overall Answerable, n=25)** | 96.0% | 100.0% | 100.0% |
| Recall (Standard Factual, n=17) | 100.0% | 100.0% | 100.0% |
| Recall (Stressed / Hinglish / Telugu-Eng, n=8) | 87.5% | 100.0% | 100.0% |
| **MRR (Overall Answerable, n=25)** | 0.883 | 0.973 | 0.970 |
| MRR (Stressed / Code-Mixed, n=8) | 0.635 | 1.000 | 1.000 |
| **True Refusal Rate (Unanswerable, n=7)** | 100.0% | 100.0% | 100.0% |
| False Refusal Rate (Answerable, n=25) | 8.0% | 4.0% | 4.0% |
| Citation Validity (Answered Queries) | 100.0% | 95.8% | 100.0% |
| **Fact Correctness (Answered)** | 81.3% | 81.5% | 84.4% |
| End-to-End Fact Score (All Answerable) | 74.8% | 78.2% | 81.1% |
| Sentence Grounding Cosine (Mean) | 0.8692 | 0.8706 | 0.8734 |
| Latency p50 / p95 (ms, incl. Groq backoff) | 3821.8 / 9692.4 | 5376.1 / 8799.3 | 7531.6 / 12157.8 |

## 2. ML Confidence Gate Threshold Sweep (`top_dense_score < tau`)

| Threshold `tau` | Unanswerable Blocked (Recall) | Answerable False-Blocked | Gate Precision |
| --: | :-: | :-: | --: |
| 0.810 | 0/7 (0.0%) | 0/25 | 1.000 |
| 0.825 | 0/7 (0.0%) | 0/25 | 1.000 |
| 0.835 | 0/7 (0.0%) | 0/25 | 1.000 |
| 0.845 | 3/7 (42.9%) | 1/25 | 0.750 |
| 0.855 | 5/7 (71.4%) | 2/25 | 0.714 |
| 0.865 | 6/7 (85.7%) | 3/25 | 0.667 |

## 3. Automated Worst-5 Failure Analysis (Config C: Tuned Hybrid)

| ID | Category | Top Dense | Failure Mode | Expected vs. Retrieved Docs |
| :--- | :--- | --: | :--- | :--- |
| Q01 | English | 0.9089 | False Refusal (Correct Doc Retrieved, System Refused) | exp=['mwpsc_act_2007_pdf', 'mwpsc_amendment_bill_2019_summary'] vs got=['mwpsc_act_2007_pdf', 'tn_mwpsc_welfare', 'mwpsc_act_2007_pdf', 'mwpsc_amendment_bill_2019_pdf', 'mwpsc_act_2007_pdf', 'mwpsc_amendment_bill_2019_pdf'] |
| Q18 | Hinglish | 0.8455 | Incomplete Key Fact Coverage | exp=['mwpsc_act_2007_pdf', 'mwpsc_amendment_bill_2019_summary'] vs got=['mwpsc_act_2007_pdf', 'mwpsc_amendment_bill_2019_pdf', 'pib_nsap_ignoaps_pdf', 'dosje_ipsrc', 'pib_rvy_elderline_update', 'dosje_ipsrc'] |
| Q08 | English | 0.8844 | Lowest Composite Score (Passed) | exp=['nsi_interest_rates'] vs got=['nsi_interest_rates', 'nsi_interest_rates', 'nsi_interest_rates', 'nsi_schemes_glance', 'nsi_pomis', 'nsi_scss'] |
| Q03 | English | 0.8980 | Lowest Composite Score (Passed) | exp=['mwpsc_act_2007_pdf'] vs got=['mwpsc_act_2007_pdf', 'mwpsc_act_2007_pdf', 'mwpsc_amendment_bill_2019_pdf', 'mwpsc_act_2007_pdf', 'mwpsc_amendment_bill_2019_pdf', 'mwpsc_amendment_bill_2019_pdf'] |
| Q17 | Hinglish | 0.8692 | Lowest Composite Score (Passed) | exp=['dosje_rvy', 'pib_rvy_elderline_update'] vs got=['dosje_rvy', 'dosje_rvy', 'dosje_rvy', 'pib_ayushman_70plus_cabinet', 'pib_nsap_ignoaps_pdf', 'pib_elderly_states_2026'] |
