# Check for shared data sets (post hoc, decided after the test results were read)

Functions of analysis/ unchanged; the main analysis and the D-c check came out equal to the stored tables first. Holm within each family (8 baselines, 5 ablations), as in the protocol.

## (a) without the test tasks that share a data set with a prototype task: 41 tasks

Left out (6): yahpo/rbv2_aknn/1590/repl, yahpo/rbv2_ranger/40923/trainsize, yahpo/rbv2_svm/40981/repl, yahpo/lcbench/189865/epoch, yahpo/lcbench/167190/epoch, jahs_bench_201/cifar10

### section4 baselines budget 50

| BSES against | median_regret_bses | median_regret_other | median_difference | tasks_better | tasks_worse | tasks_equal | effect_size | p_raw | p_holm | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random search | 0.022 | 0.046 | 5.61e-03 | 31 | 8 | 2 | 0.630 | 4.5e-04 | 0.003 | BSES better |
| Hyperband | 0.022 | 0.038 | 1.12e-03 | 31 | 7 | 3 | 0.542 | 0.002 | 0.007 | BSES better |
| DEHB | 0.022 | 0.055 | 4.15e-03 | 31 | 8 | 2 | 0.660 | 2.3e-04 | 0.002 | BSES better |
| SMAC with Hyperband | 0.022 | 0.026 | 0.000 | 12 | 20 | 9 | -0.267 | 0.136 | 0.271 | no difference shown |
| TPE | 0.022 | 0.030 | 1.19e-05 | 21 | 18 | 2 | 0.088 | 0.622 | 0.622 | no difference shown |
| CMA-ES | 0.022 | 0.055 | 6.35e-03 | 31 | 9 | 1 | 0.569 | 0.001 | 0.007 | BSES better |
| PSO | 0.022 | 0.053 | 7.17e-03 | 31 | 8 | 2 | 0.641 | 3.5e-04 | 0.002 | BSES better |
| DE | 0.022 | 0.047 | 4.99e-03 | 31 | 8 | 2 | 0.560 | 0.002 | 0.007 | BSES better |

### section5 ablations budget 50

| BSES against | median_regret_bses | median_regret_other | median_difference | tasks_better | tasks_worse | tasks_equal | effect_size | p_raw | p_holm | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BSES without the swarm (A1) | 0.022 | 0.031 | 0.000 | 16 | 19 | 6 | -0.109 | 0.542 | 1.000 | no difference shown |
| BSES without the ES (A2) | 0.022 | 0.039 | 1.56e-04 | 23 | 10 | 8 | 0.403 | 0.024 | 0.122 | no difference shown |
| BSES without B1 (A3) | 0.022 | 0.023 | 0.000 | 19 | 13 | 9 | 0.193 | 0.282 | 0.958 | no difference shown |
| BSES without B3 (A4) | 0.022 | 0.024 | 0.000 | 17 | 12 | 12 | 0.210 | 0.239 | 0.958 | no difference shown |
| BSES without H2 (A5) | 0.022 | 0.020 | 0.000 | 16 | 14 | 11 | 0.113 | 0.529 | 1.000 | no difference shown |

### section6 friedman nemenyi budgets 10 50

| budget | method | mean rank | p Friedman | critical difference | different from |
| --- | --- | --- | --- | --- | --- |
| 10.000 | BSES | 3.329 | 1.4e-13 | 1.876 | Random search, DE, PSO, TPE, CMA-ES |
| 10.000 | Hyperband | 3.366 | 1.4e-13 | 1.876 | Random search, DE, PSO, TPE, CMA-ES |
| 10.000 | SMAC with Hyperband | 3.915 | 1.4e-13 | 1.876 | PSO, TPE, CMA-ES |
| 10.000 | DEHB | 4.171 | 1.4e-13 | 1.876 | CMA-ES |
| 10.000 | Random search | 5.646 | 1.4e-13 | 1.876 | BSES, Hyperband |
| 10.000 | DE | 5.695 | 1.4e-13 | 1.876 | BSES, Hyperband |
| 10.000 | PSO | 5.817 | 1.4e-13 | 1.876 | BSES, Hyperband, SMAC with Hyperband |
| 10.000 | TPE | 6.037 | 1.4e-13 | 1.876 | BSES, Hyperband, SMAC with Hyperband |
| 10.000 | CMA-ES | 7.024 | 1.4e-13 | 1.876 | BSES, Hyperband, SMAC with Hyperband, DEHB |
| 50.000 | SMAC with Hyperband | 3.037 | 7.0e-18 | 1.876 | Hyperband, DEHB, DE, CMA-ES, PSO, Random search |
| 50.000 | TPE | 3.134 | 7.0e-18 | 1.876 | DEHB, DE, CMA-ES, PSO, Random search |
| 50.000 | BSES | 3.378 | 7.0e-18 | 1.876 | DEHB, DE, CMA-ES, PSO, Random search |
| 50.000 | Hyperband | 4.963 | 7.0e-18 | 1.876 | SMAC with Hyperband, Random search |
| 50.000 | DEHB | 5.671 | 7.0e-18 | 1.876 | SMAC with Hyperband, TPE, BSES |
| 50.000 | DE | 5.780 | 7.0e-18 | 1.876 | SMAC with Hyperband, TPE, BSES |
| 50.000 | CMA-ES | 5.817 | 7.0e-18 | 1.876 | SMAC with Hyperband, TPE, BSES |
| 50.000 | PSO | 6.354 | 7.0e-18 | 1.876 | SMAC with Hyperband, TPE, BSES |
| 50.000 | Random search | 6.866 | 7.0e-18 | 1.876 | SMAC with Hyperband, TPE, BSES, Hyperband |

### against main analysis

| test | p main | p check | effect main | effect check | conclusion main | conclusion check | changes side |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wilcoxon, BSES against Random search, budget 50 | 2.8e-04 | 0.003 | 0.682 | 0.630 | BSES better | BSES better | no |
| Wilcoxon, BSES against Hyperband, budget 50 | 0.001 | 0.007 | 0.601 | 0.542 | BSES better | BSES better | no |
| Wilcoxon, BSES against DEHB, budget 50 | 2.3e-04 | 0.002 | 0.700 | 0.660 | BSES better | BSES better | no |
| Wilcoxon, BSES against SMAC with Hyperband, budget 50 | 0.367 | 0.271 | -0.223 | -0.267 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against TPE, budget 50 | 0.882 | 0.622 | 0.025 | 0.088 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against CMA-ES, budget 50 | 6.8e-04 | 0.007 | 0.639 | 0.569 | BSES better | BSES better | no |
| Wilcoxon, BSES against PSO, budget 50 | 2.6e-04 | 0.002 | 0.691 | 0.641 | BSES better | BSES better | no |
| Wilcoxon, BSES against DE, budget 50 | 8.7e-04 | 0.007 | 0.620 | 0.560 | BSES better | BSES better | no |
| Wilcoxon, BSES against BSES without the swarm (A1), budget 50 | 1.000 | 1.000 | -0.064 | -0.109 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against BSES without the ES (A2), budget 50 | 0.069 | 0.122 | 0.412 | 0.403 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against BSES without B1 (A3), budget 50 | 1.000 | 0.958 | 0.109 | 0.193 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against BSES without B3 (A4), budget 50 | 1.000 | 0.958 | 0.015 | 0.210 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against BSES without H2 (A5), budget 50 | 1.000 | 1.000 | 0.145 | 0.113 | no difference shown | no difference shown | no |
| Friedman, budget 10 | 4.5e-18 | 1.4e-13 | - | - | rejected | rejected | no |
| Nemenyi, Random search and SMAC with Hyperband, budget 10 | - | - | - | - | different | no difference shown | yes |
| Nemenyi, DEHB and TPE, budget 10 | - | - | - | - | different | no difference shown | yes |
| Nemenyi, SMAC with Hyperband and DE, budget 10 | - | - | - | - | different | no difference shown | yes |
| Friedman, budget 50 | 1.0e-23 | 7.0e-18 | - | - | rejected | rejected | no |
| Nemenyi, Hyperband and TPE, budget 50 | - | - | - | - | different | no difference shown | yes |

### section4 baselines budget 10 not in protocol

| BSES against | median_regret_bses | median_regret_other | median_difference | tasks_better | tasks_worse | tasks_equal | effect_size | p_raw | p_holm | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random search | 0.076 | 0.098 | 9.11e-03 | 30 | 11 | 0 | 0.526 | 0.003 | 0.011 | BSES better |
| Hyperband | 0.076 | 0.081 | 0.000 | 19 | 18 | 4 | 0.164 | 0.361 | 0.361 | no difference shown |
| DEHB | 0.076 | 0.085 | 1.07e-03 | 22 | 16 | 3 | 0.338 | 0.059 | 0.178 | no difference shown |
| SMAC with Hyperband | 0.076 | 0.081 | 1.31e-03 | 24 | 14 | 3 | 0.257 | 0.152 | 0.304 | no difference shown |
| TPE | 0.076 | 0.104 | 0.017 | 31 | 10 | 0 | 0.635 | 2.3e-04 | 0.001 | BSES better |
| CMA-ES | 0.076 | 0.105 | 0.026 | 33 | 7 | 1 | 0.729 | 4.7e-05 | 3.8e-04 | BSES better |
| PSO | 0.076 | 0.099 | 0.013 | 34 | 7 | 0 | 0.654 | 1.4e-04 | 9.8e-04 | BSES better |
| DE | 0.076 | 0.105 | 8.99e-03 | 34 | 7 | 0 | 0.593 | 6.3e-04 | 0.003 | BSES better |

### section5 ablations budget 10 not in protocol

| BSES against | median_regret_bses | median_regret_other | median_difference | tasks_better | tasks_worse | tasks_equal | effect_size | p_raw | p_holm | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BSES without the swarm (A1) | 0.076 | 0.071 | 6.27e-04 | 23 | 15 | 3 | 0.324 | 0.071 | 0.353 | no difference shown |
| BSES without the ES (A2) | 0.076 | 0.084 | 2.12e-04 | 24 | 14 | 3 | 0.289 | 0.107 | 0.427 | no difference shown |
| BSES without B1 (A3) | 0.076 | 0.075 | 0.000 | 17 | 19 | 5 | 0.093 | 0.604 | 1.000 | no difference shown |
| BSES without B3 (A4) | 0.076 | 0.076 | 0.000 | 0 | 0 | 41 | 0.000 | 1.000 | 1.000 | no difference shown |
| BSES without H2 (A5) | 0.076 | 0.076 | 0.000 | 0 | 0 | 41 | 0.000 | 1.000 | 1.000 | no difference shown |

### Expected against found

| quantity | expected | found |
| --- | --- | --- |
| tasks | 41 | 41 |
| largest Holm p of the six | 0.0075 | 0.00749704 |
| smac_mf | 0.271 | 0.27135 |
| tpe | 0.622 | 0.62242 |
| baselines beaten | the same six as in the main analysis | 6, the same |

## (b) without the test tasks that share a data set with a prototype or development task: 33 tasks

Left out (14): yahpo/rbv2_aknn/24/repl, yahpo/rbv2_aknn/24/trainsize, yahpo/rbv2_aknn/1590/repl, yahpo/rbv2_aknn/40996/trainsize, yahpo/rbv2_glmnet/54/repl, yahpo/rbv2_ranger/40923/trainsize, yahpo/rbv2_rpart/18/repl, yahpo/rbv2_super/458/repl, yahpo/rbv2_super/1479/repl, yahpo/rbv2_svm/40981/repl, yahpo/lcbench/189865/epoch, yahpo/lcbench/167190/epoch, jahs_bench_201/cifar10, jahs_bench_201/fashion_mnist

### section4 baselines budget 50

| BSES against | median_regret_bses | median_regret_other | median_difference | tasks_better | tasks_worse | tasks_equal | effect_size | p_raw | p_holm | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random search | 0.038 | 0.071 | 6.24e-03 | 25 | 6 | 2 | 0.660 | 9.5e-04 | 0.006 | BSES better |
| Hyperband | 0.038 | 0.060 | 1.22e-03 | 24 | 6 | 3 | 0.547 | 0.006 | 0.018 | BSES better |
| DEHB | 0.038 | 0.069 | 9.77e-03 | 25 | 6 | 2 | 0.717 | 3.3e-04 | 0.003 | BSES better |
| SMAC with Hyperband | 0.038 | 0.037 | 0.000 | 10 | 15 | 8 | -0.223 | 0.263 | 0.527 | no difference shown |
| TPE | 0.038 | 0.040 | 0.000 | 16 | 15 | 2 | 0.089 | 0.655 | 0.655 | no difference shown |
| CMA-ES | 0.038 | 0.068 | 0.014 | 25 | 7 | 1 | 0.620 | 0.002 | 0.009 | BSES better |
| PSO | 0.038 | 0.069 | 9.37e-03 | 25 | 6 | 2 | 0.674 | 7.3e-04 | 0.005 | BSES better |
| DE | 0.038 | 0.060 | 7.20e-03 | 25 | 6 | 2 | 0.585 | 0.003 | 0.014 | BSES better |

### section5 ablations budget 50

| BSES against | median_regret_bses | median_regret_other | median_difference | tasks_better | tasks_worse | tasks_equal | effect_size | p_raw | p_holm | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BSES without the swarm (A1) | 0.038 | 0.047 | 0.000 | 11 | 16 | 6 | -0.146 | 0.464 | 1.000 | no difference shown |
| BSES without the ES (A2) | 0.038 | 0.059 | 1.56e-04 | 18 | 8 | 7 | 0.355 | 0.075 | 0.376 | no difference shown |
| BSES without B1 (A3) | 0.038 | 0.035 | 0.000 | 14 | 10 | 9 | 0.182 | 0.361 | 1.000 | no difference shown |
| BSES without B3 (A4) | 0.038 | 0.031 | 0.000 | 15 | 10 | 8 | 0.216 | 0.279 | 1.000 | no difference shown |
| BSES without H2 (A5) | 0.038 | 0.032 | 0.000 | 12 | 13 | 8 | 0.034 | 0.865 | 1.000 | no difference shown |

### section6 friedman nemenyi budgets 10 50

| budget | method | mean rank | p Friedman | critical difference | different from |
| --- | --- | --- | --- | --- | --- |
| 10.000 | BSES | 3.227 | 6.3e-12 | 2.091 | Random search, DE, TPE, PSO, CMA-ES |
| 10.000 | Hyperband | 3.303 | 6.3e-12 | 2.091 | Random search, DE, TPE, PSO, CMA-ES |
| 10.000 | SMAC with Hyperband | 3.894 | 6.3e-12 | 2.091 | PSO, CMA-ES |
| 10.000 | DEHB | 4.091 | 6.3e-12 | 2.091 | CMA-ES |
| 10.000 | Random search | 5.500 | 6.3e-12 | 2.091 | BSES, Hyperband |
| 10.000 | DE | 5.864 | 6.3e-12 | 2.091 | BSES, Hyperband |
| 10.000 | TPE | 5.955 | 6.3e-12 | 2.091 | BSES, Hyperband |
| 10.000 | PSO | 6.045 | 6.3e-12 | 2.091 | BSES, Hyperband, SMAC with Hyperband |
| 10.000 | CMA-ES | 7.121 | 6.3e-12 | 2.091 | BSES, Hyperband, SMAC with Hyperband, DEHB |
| 50.000 | TPE | 3.106 | 5.8e-14 | 2.091 | DEHB, DE, CMA-ES, PSO, Random search |
| 50.000 | SMAC with Hyperband | 3.121 | 5.8e-14 | 2.091 | DEHB, DE, CMA-ES, PSO, Random search |
| 50.000 | BSES | 3.364 | 5.8e-14 | 2.091 | DEHB, DE, CMA-ES, PSO, Random search |
| 50.000 | Hyperband | 4.833 | 5.8e-14 | 2.091 | none |
| 50.000 | DEHB | 5.742 | 5.8e-14 | 2.091 | TPE, SMAC with Hyperband, BSES |
| 50.000 | DE | 5.758 | 5.8e-14 | 2.091 | TPE, SMAC with Hyperband, BSES |
| 50.000 | CMA-ES | 6.136 | 5.8e-14 | 2.091 | TPE, SMAC with Hyperband, BSES |
| 50.000 | PSO | 6.167 | 5.8e-14 | 2.091 | TPE, SMAC with Hyperband, BSES |
| 50.000 | Random search | 6.773 | 5.8e-14 | 2.091 | TPE, SMAC with Hyperband, BSES |

### against main analysis

| test | p main | p check | effect main | effect check | conclusion main | conclusion check | changes side |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wilcoxon, BSES against Random search, budget 50 | 2.8e-04 | 0.006 | 0.682 | 0.660 | BSES better | BSES better | no |
| Wilcoxon, BSES against Hyperband, budget 50 | 0.001 | 0.018 | 0.601 | 0.547 | BSES better | BSES better | no |
| Wilcoxon, BSES against DEHB, budget 50 | 2.3e-04 | 0.003 | 0.700 | 0.717 | BSES better | BSES better | no |
| Wilcoxon, BSES against SMAC with Hyperband, budget 50 | 0.367 | 0.527 | -0.223 | -0.223 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against TPE, budget 50 | 0.882 | 0.655 | 0.025 | 0.089 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against CMA-ES, budget 50 | 6.8e-04 | 0.009 | 0.639 | 0.620 | BSES better | BSES better | no |
| Wilcoxon, BSES against PSO, budget 50 | 2.6e-04 | 0.005 | 0.691 | 0.674 | BSES better | BSES better | no |
| Wilcoxon, BSES against DE, budget 50 | 8.7e-04 | 0.014 | 0.620 | 0.585 | BSES better | BSES better | no |
| Wilcoxon, BSES against BSES without the swarm (A1), budget 50 | 1.000 | 1.000 | -0.064 | -0.146 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against BSES without the ES (A2), budget 50 | 0.069 | 0.376 | 0.412 | 0.355 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against BSES without B1 (A3), budget 50 | 1.000 | 1.000 | 0.109 | 0.182 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against BSES without B3 (A4), budget 50 | 1.000 | 1.000 | 0.015 | 0.216 | no difference shown | no difference shown | no |
| Wilcoxon, BSES against BSES without H2 (A5), budget 50 | 1.000 | 1.000 | 0.145 | 0.034 | no difference shown | no difference shown | no |
| Friedman, budget 10 | 4.5e-18 | 6.3e-12 | - | - | rejected | rejected | no |
| Nemenyi, Random search and SMAC with Hyperband, budget 10 | - | - | - | - | different | no difference shown | yes |
| Nemenyi, DEHB and TPE, budget 10 | - | - | - | - | different | no difference shown | yes |
| Nemenyi, SMAC with Hyperband and TPE, budget 10 | - | - | - | - | different | no difference shown | yes |
| Nemenyi, SMAC with Hyperband and DE, budget 10 | - | - | - | - | different | no difference shown | yes |
| Friedman, budget 50 | 1.0e-23 | 5.8e-14 | - | - | rejected | rejected | no |
| Nemenyi, Random search and Hyperband, budget 50 | - | - | - | - | different | no difference shown | yes |
| Nemenyi, Hyperband and SMAC with Hyperband, budget 50 | - | - | - | - | different | no difference shown | yes |
| Nemenyi, Hyperband and TPE, budget 50 | - | - | - | - | different | no difference shown | yes |

### section4 baselines budget 10 not in protocol

| BSES against | median_regret_bses | median_regret_other | median_difference | tasks_better | tasks_worse | tasks_equal | effect_size | p_raw | p_holm | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random search | 0.116 | 0.113 | 0.018 | 24 | 9 | 0 | 0.544 | 0.005 | 0.022 | BSES better |
| Hyperband | 0.116 | 0.118 | 0.000 | 16 | 13 | 4 | 0.244 | 0.221 | 0.281 | no difference shown |
| DEHB | 0.116 | 0.110 | 4.09e-03 | 19 | 11 | 3 | 0.412 | 0.039 | 0.117 | no difference shown |
| SMAC with Hyperband | 0.116 | 0.110 | 1.76e-03 | 19 | 11 | 3 | 0.294 | 0.140 | 0.281 | no difference shown |
| TPE | 0.116 | 0.117 | 0.028 | 25 | 8 | 0 | 0.676 | 4.0e-04 | 0.002 | BSES better |
| CMA-ES | 0.116 | 0.168 | 0.032 | 27 | 5 | 1 | 0.759 | 1.4e-04 | 0.001 | BSES better |
| PSO | 0.116 | 0.130 | 0.022 | 28 | 5 | 0 | 0.693 | 2.7e-04 | 0.002 | BSES better |
| DE | 0.116 | 0.121 | 0.015 | 27 | 6 | 0 | 0.619 | 0.001 | 0.007 | BSES better |

### section5 ablations budget 10 not in protocol

| BSES against | median_regret_bses | median_regret_other | median_difference | tasks_better | tasks_worse | tasks_equal | effect_size | p_raw | p_holm | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BSES without the swarm (A1) | 0.116 | 0.100 | 1.51e-03 | 18 | 12 | 3 | 0.422 | 0.034 | 0.171 | no difference shown |
| BSES without the ES (A2) | 0.116 | 0.109 | 5.07e-04 | 20 | 10 | 3 | 0.373 | 0.062 | 0.247 | no difference shown |
| BSES without B1 (A3) | 0.116 | 0.115 | 0.000 | 14 | 14 | 5 | 0.118 | 0.555 | 1.000 | no difference shown |
| BSES without B3 (A4) | 0.116 | 0.116 | 0.000 | 0 | 0 | 33 | 0.000 | 1.000 | 1.000 | no difference shown |
| BSES without H2 (A5) | 0.116 | 0.116 | 0.000 | 0 | 0 | 33 | 0.000 | 1.000 | 1.000 | no difference shown |

### Expected against found

| quantity | expected | found |
| --- | --- | --- |
| tasks | 33 | 33 |
| largest Holm p of the six | 0.0183 | 0.0182681 |
| smac_mf | 0.527 | 0.526608 |
| tpe | 0.655 | 0.655088 |
| baselines beaten | the same six as in the main analysis | 6, the same |

