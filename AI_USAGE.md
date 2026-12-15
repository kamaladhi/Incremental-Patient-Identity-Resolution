# AI usage and verification notes

## Tools used
- **Gemini** was used as a coding and debugging assistant for targeted tasks: reviewing pipeline edge cases, diagnosing runtime bottlenecks, and drafting sections of documentation and test scaffolding. All core design choices, dataset/evaluation checks, database runs, and final code reviews were verified against reproducible script outputs and PostgreSQL 17 execution.

## Three issues caught in AI-assisted suggestions and how they were fixed

1. **Leap-day DOB corruption crashed on non-leap years.**
   - *Issue:* A drafted year-shift helper called `value.replace(year=target_year)` directly, which raises `ValueError` when the source DOB is February 29 and `target_year` is not a leap year.
   - *How caught & fixed:* Running the generator surfaced the `ValueError`. Caught `ValueError` to clamp to February 28 (`data/generate.py`) and added a regression test in `tests/test_data_pipeline.py::test_dob_year_corruption_handles_leap_day`.

2. **Batch matching hit `MemoryError` on 140,000 training records.**
   - *Issue:* Initial inference materialized all ~1.85M candidate pair feature dicts in memory at once (`app/matching/inference.py`) and computed `_reason_codes` for every pair below `review_threshold` (`app/matching/cluster.py`).
   - *How caught & fixed:* Running `python -m db.bootstrap_history` on the full `140,000`-record train split failed with `MemoryError`. Updated `match_records` to score candidate pairs in `50,000`-pair chunks and deferred `_reason_codes` past the `review_threshold` filter, completing the 140k-row match (`1,852,743` pairs) in `38.99s` and persisting `77,069` entities into PostgreSQL.

3. **`EXPLAIN (FORMAT JSON)` failed with `KeyError: 0` under `dict_row`.**
   - *Issue:* `db/measure_index_plans.py` opened the `psycopg` connection with `row_factory=dict_row`, then accessed `cursor.fetchone()[0]` expecting a positional tuple.
   - *How caught & fixed:* Running `python -m db.measure_index_plans` against live PostgreSQL 17 raised `KeyError: 0`. Updated `_explain` to read `row["QUERY PLAN"]` when `row` is a `dict`, then re-ran to capture valid before/after plans (`20.457 ms` → `0.191 ms`) in `reports/candidate_index_plans.json`.
