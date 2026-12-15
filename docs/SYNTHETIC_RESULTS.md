# Frozen synthetic run results

These numbers are from the repository's generated synthetic data only. They do not measure clinical or real-world patient matching performance.

## Reproduction details

- Generator seed: `42` (`100,000` latent entities, `200,000` records, `285,842` corruption events, `25,000` hard-negative entities)
- Entity/household split seed: `420` (`140,000` train / `20,000` development / `40,000` test)
- Model: `pair-hgb-v1` (HistGradientBoosting pair classifier)
- Selected auto-link threshold: `0.78`, chosen strictly via **5-fold entity-disjoint out-of-fold CV** on `train` (dev was not used for training or threshold tuning)
- Calibration: raw model score (`brier_score = 0.00593`, `ECE = 0.00462`); Platt scaling lowered ECE (`0.00168`) but raised Brier slightly (`0.00618`), so raw scores were retained
- Test assignment artifact: `predictions/test_predictions.csv`
- SHA-256: `495B2C660253E328921BEAC0514731D716BE56E454C77EA0B3E343CD43B096B2`

The prediction artifact was generated from test records without reading test labels. The test evaluator was run once after model and policy freeze. No model or threshold changes were made from the test result.

## Entity-disjoint cross-validation (`train`)

- 5-fold entity-disjoint CV F1 at `0.50`: `0.9196 ± 0.0016` across folds
- Out-of-fold direct-pair F1 at selected threshold `0.78`: `0.9227` (`0.9789` precision / `0.8725` recall), compared with `0.8771` (`0.9390` precision / `0.8229` recall) for the rules baseline at OOF threshold `0.30`

## Out-of-sample development results (`20,000` records, `12,000` true pairs)

The development split produced `47,488` candidate pairs with `0.8873` candidate recall. Direct pairwise F1 (including blocking misses) was `0.9056` for the classifier vs `0.8454` for the rules baseline (**+6.01 F1**).

### End-to-end cluster ablations (`reports/dev_ablations.json`)

| Variant | Candidates | Cand. Recall | Precision | Recall | Pairwise F1 | B-cubed F1 | False Merges | Impure Clusters | Reviews |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact-ID baseline | 47,488 | 0.8873 | 0.8081 | 0.4335 | 0.5643 | 0.8174 | 1,235 | 472 | 0 |
| Rules (connected components) | 47,488 | 0.8873 | 0.7893 | 0.8437 | 0.8156 | 0.9265 | 2,703 | 601 | 0 |
| Rules (guarded clustering) | 47,488 | 0.8873 | 0.9336 | 0.8183 | 0.8722 | 0.9405 | 698 | 221 | 6,208 |
| Single-pass `phone_birth_year` + HGB | 7,610 | 0.5058 | 0.9729 | 0.4848 | 0.6472 | 0.8472 | 162 | 71 | 1,235 |
| Single-pass `family_birth_year` + HGB | 45,490 | 0.7488 | 0.9572 | 0.7127 | 0.8170 | 0.9163 | 382 | 138 | 1,992 |
| HGB (connected components) | 47,488 | 0.8873 | 0.8881 | 0.8888 | 0.8884 | 0.9533 | 1,344 | 325 | 0 |
| **HGB (guarded clustering @ `0.78`)** | **47,488** | **0.8873** | **0.9593** | **0.8611** | **0.9076** | **0.9561** | **438** | **139** | **2,038** |

Guarded clustering reduced false merges by **67%** (`1,344` → `438`) and impure clusters by **57%** (`325` → `139`) over naive connected components while raising pairwise F1 (`0.8884` → `0.9076`).

Of the `2,038` dev review cases (`4.29%` of candidates), `1,439` were `lookalike_hard_conflict`, `337` were `below_auto_threshold`, `230` were `cluster_contains_lookalike_conflict`, and `32` were `weak_cluster_bridge`. Of the `441` candidate-present missed links, `394` were routed to the review queue rather than silently dropped. Detailed error slices (including missing-field buckets, corruption-count buckets, and source-pair counts) and concrete examples are in `reports/dev_error_analysis.json`, and the threshold/review-workload curve is in `reports/dev_ablations.json`.

## Frozen synthetic test results (`40,000` records, `24,000` true pairs)

The `40,000` test records produced `168,467` candidate pairs, `4,302` review cases, and `22,467` predicted groups.

| Metric | Overall | `shared_household` | `common_surname` | `family_lookalike` | `twin_lookalike` | `sparse` |
|---|---:|---:|---:|---:|---:|---:|
| Pairwise precision | 0.9422 | 0.9990 | 0.9935 | 0.9813 | 0.8172 | 0.8906 |
| Pairwise recall | 0.8557 | 0.8863 | 0.8920 | 0.8965 | 0.8875 | 0.6453 |
| Pairwise F1 | **0.8969** | 0.9393 | 0.9400 | 0.9370 | 0.8509 | 0.7483 |
| B-cubed F1 | **0.9531** | 0.9733 | 0.9743 | 0.9653 | 0.9451 | 0.8944 |
| Impure clusters | 356 | 2 | 9 | 27 | 123 | 78 |

- True co-member pairs: `24,000` | Predicted co-member pairs: `21,798` (`20,537` true positives, `1,261` false-merge pairs) | Split true entities: `2,818`
- The dev-to-test pairwise F1 gap is `0.0107` (`0.9076` → `0.8969`), showing stable generalization without tuning on test.

## PostgreSQL runtime & query-plan evidence (`reports/candidate_index_plans.json`)

Bootstrapped `140,000` training records into PostgreSQL 17 (`postgres:17-alpine`) via `db.init` and `db.bootstrap_history` (`77,069` entities, `22,171` review items), then ran `python -m db.measure_index_plans`:

- **Before candidate indexes (`ANALYZE` run first):** `Gather` + parallel `Seq Scan` on `normalized_record`, `2,807` shared hit blocks, **`20.457 ms`** execution time.
- **After the 5 composite/expression B-tree indexes:** `BitmapOr` combining `Bitmap Index Scan` across `ix_norm_phone_birth_year`, `ix_norm_family_birth_year`, `ix_norm_dob_given_key`, and `ix_norm_member_family` + `Bitmap Heap Scan`, `21` total buffer blocks (`10` hit + `11` read), **`0.191 ms`** execution time (**107× speedup**, **99.3% fewer blocks**).

## Remaining limitations

- Synthetic data uses Faker `en_IN` and rule-based corruptions rather than real clinical data; re-adapt `app/sources/source_e.py` to the official fifth-source schema if provided at evaluation.
- Blocking (`0.8873` dev candidate recall) and sparse multi-missingness records (`0.7483` test F1) plus `twin_lookalike` precision (`0.8172` test) remain the primary documented error sources.
