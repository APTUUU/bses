# Shared data sets: found against expected

## Shared with a prototype task: 6 found, 6 expected

- Found but not expected: none
- Expected but not found: none

## In addition, shared with a development task: 8 found, 8 expected

- Found but not expected: none
- Expected but not found: none

## Test tasks that share a data set with each other (not asked for, not used in any check)

- openml:24: yahpo/rbv2_aknn/24/repl; yahpo/rbv2_aknn/24/trainsize
- openml:40685: yahpo/rbv2_xgboost/40685/trainsize; yahpo/lcbench/146212/epoch
- openml:40996: yahpo/rbv2_aknn/40996/trainsize; jahs_bench_201/fashion_mnist
- openml:41164: yahpo/rbv2_svm/41164/trainsize; yahpo/lcbench/168910/epoch
- openml:4154: yahpo/rbv2_ranger/4154/repl; yahpo/rbv2_ranger/4154/trainsize

## Related data under another OpenML id (not counted as shared: the rule compares data set ids)

- mfeat-factors (12), mfeat-karhunen (16) and mfeat-morphological (18) are "one of a set of 6 datasets describing features of handwritten numerals", from the same 2,000 digits (OpenML descriptions). 16 is a prototype task (rbv2_xgboost/16), 18 is a development and a test task, 12 is the test task yahpo/lcbench/167152/epoch, which is in neither list.
- Australian (40981) "is derived from credit-approval" (29), the development task rbv2_super/29. The test task rbv2_svm/40981 is already in the list, through the prototypes.
