# Incremental-Patient-Identity-Resolution



A local, source-aware patient-record matching workbench for the ValueHealth AI Track E hackathon. It uses seeded synthetic records, multi-pass candidate blocking, interpretable pair features, a small local classifier, cautious cluster grouping, PostgreSQL persistence, and a review workbench. No external matching API or pretrained language model is used.

This repository is a hackathon prototype, not a clinical identity service. Use only synthetic data. The source-E field mapping is provisional until the organizers provide the kickoff format.

## Current implementation status

- Implemented and verified: seeded hard-case data generation and household-grouped entity-disjoint splits; 5-fold entity-disjoint CV threshold selection; rules and exact-ID baseline ablations; review-workload sweeps; development error slices; FastAPI and Streamlit workbench; PostgreSQL 17 schema, 140k-record history bootstrap (`77,069` entities), and `EXPLAIN (ANALYZE, BUFFERS)` query-plan capture (`20.457 ms` → `0.191 ms`); plus provisional source-E late-batch generation (`6,000` records).
- Provisional placeholder: `app/sources/source_e.py` is structured for the hackathon fifth-source format and should be adapted if an alternate kickoff schema is supplied.
- Do not claim the synthetic scores as real-world or clinical performance. Sealed-test truth remained unused until model and policy freeze.

## Requirements

- Python 3.11 or newer
- PostgreSQL 17 (Docker Compose is provided)
- Git

## Local setup

PowerShell:

```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the API and workbench in separate terminals:

```powershell
python -m uvicorn app.main:app --reload
```

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
streamlit run ui/workbench.py
```

The API documentation is at http://127.0.0.1:8000/docs. `/health` checks process liveness; `/ready` also checks that PostgreSQL is reachable and the schema is initialized.

The Streamlit Match tab persists assignments, so matching from the UI requires an initialized PostgreSQL database and a trained model. The API can still run without PostgreSQL for liveness/version checks, and `POST /match` can be called with `persist: false` for an in-memory batch result.

## Reproduce the synthetic data

By default the seeded generator creates 100,000 latent entities and 200,000 source records, with difficult synthetic cases such as typos, field omissions, shared household values, lookalikes, and changed addresses. Truth, corruption, and cohort labels are kept separate from matcher input. Generated data is ignored by Git.

```powershell
python -m data.generate --entities 100000 --seed 42
python -m data.split --seed 420
```

The entity-level split targets 70% train, 10% development, and 20% sealed test. With the default record distribution, expected counts are 140,000 / 20,000 / 40,000. Check the generated manifest against kickoff requirements. More detail is in [DATA.md](DATA.md).

For a quick pipeline check, generate a small dataset with an entity count divisible by five, such as `--entities 100`, then split it.

## Train and evaluate the matcher

Train the local classifier and compare it with the transparent rules baseline:

```powershell
python -m app.matching.train
```

The training code uses train records for model fitting and development data for threshold selection and model comparison. It does not read test truth. Model artifacts are written under the ignored `models/` directory.

Create and evaluate development assignments:

```powershell
python -m eval.predict --split dev
python -m eval.evaluate --split dev
python -m eval.error_analysis --split dev
python -m eval.ablations
```

Prediction generation never reads truth. The evaluator reports pairwise cluster and B-cubed metrics, including scenario slices where available. Test assignment generation is also truth-blind:

```powershell
python -m eval.predict --split test
```

This creates `predictions/test_predictions.csv`. Only after model, threshold, and policy are frozen should sealed test scoring be run with `python -m eval.evaluate --split test --allow-test-evaluation`. Do not tune after looking at that score.

## PostgreSQL and initial history

Set up the database and bootstrap a linked initial history from training records only:

```powershell
docker compose up -d db
$env:DATABASE_URL = "postgresql://valuehealth:localdev@localhost:5432/valuehealth"
python -m db.init
python -m db.bootstrap_history --records data/splits/train_records.csv --model models/pair_model.joblib
```

The bootstrap command matches and persists the initial train records without loading truth. It creates current entities, record links, automatic decision events, and pending reviews in a transaction. Re-running the same fully linked batch returns its existing assignments. A mixed linked/unlinked batch is rejected; use the incremental path for late records.

For candidate retrieval evidence, capture plans on a populated database before creating the candidate indexes, then apply the indexes:

```powershell
python -m db.measure_index_plans
python -m db.create_indexes
```

The plan script writes `reports/candidate_index_plans.json`. Keep the actual `EXPLAIN (ANALYZE, BUFFERS)` results; PostgreSQL may reasonably choose a sequential scan for a small or broad query. No partitioning is enabled by default: at this scale the added cross-partition search risks outweigh a measured benefit that has not been shown.

## Run the full local stack

Train the model and bootstrap the initial history first. Then:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Open the Streamlit workbench at http://localhost:8501 and the API docs at http://localhost:8000/docs. Compose initializes the schema and starts PostgreSQL, API, and UI. It mounts the locally trained model from `models/`; if that artifact is absent, matching requests return a clear model-unavailable response. The database volume persists until explicitly removed.

For a new database with linked history, run the bootstrap and index commands above before using the late-batch tab. The provided source-E CSV and mapping are development placeholders only; adapt them to the actual fifth-source specification at kickoff.

## API summary

| Route | Purpose |
|---|---|
| `GET /health` | Process liveness |
| `GET /ready` | Database and schema readiness |
| `GET /version` | Build and model metadata |
| `POST /records` | Ingest and normalize canonical records |
| `POST /match` | Match a canonical batch; set `persist: true` to persist current assignments and review events |
| `POST /batches/late` | Incrementally link provisional source-E records against indexed history |
| `GET /reviews` | Read pending review items with source-record evidence |
| `POST /reviews/{decision_id}/decision` | Accept or reject a pending pair |
| `GET /entities/{entity_id}` | Inspect an entity and its active source records |
| `GET /export` | Stream active entity assignments as CSV |

Input batch limits and errors are described by the generated OpenAPI schema. The API is intended for a local demo and does not include user authentication or production PHI controls.

## Headline synthetic results

Full details, ablations, cohort slices, workload curves, and PostgreSQL `EXPLAIN` plans are in [docs/SYNTHETIC_RESULTS.md](docs/SYNTHETIC_RESULTS.md).

| Stage / Split | Precision | Recall | Pairwise F1 | B-cubed F1 | Notes |
|---|---:|---:|---:|---:|---|
| 5-fold entity-disjoint CV (`train` OOF) | `0.9789` | `0.8725` | `0.9227` | — | Selected threshold `0.78` (`0.9196 ± 0.0016` at `0.50`) |
| Rules baseline (`dev`, guarded) | `0.9336` | `0.8183` | `0.8722` | `0.9405` | `698` false merges, `6,208` reviews |
| HGB connected components (`dev`) | `0.8881` | `0.8888` | `0.8884` | `0.9533` | `1,344` false merges, `325` impure clusters |
| **HGB guarded clustering (`dev`)** | **`0.9593`** | **`0.8611`** | **`0.9076`** | **`0.9561`** | **`438` false merges (-67%), `2,038` reviews** |
| **Frozen sealed test (`40k` records)** | **`0.9422`** | **`0.8557`** | **`0.8969`** | **`0.9531`** | SHA-256 `495B2C66...096B2` |

- **Main documented limitation:** Candidate blocking recall is `0.8873` on `dev`, which caps recall on multi-corrupted `sparse` records (`0.7483` test F1). Adding a fuzzy/trigram pass is future work and intentionally omitted here so SQL candidate retrieval stays aligned with the 5 measured B-tree indexes (`20.457 ms` → `0.191 ms`).

## Schema, index rationale, and query plans

The PostgreSQL schema ([db/schema.sql](db/schema.sql)) separates immutable raw payloads (`source_record`, protected by a trigger preventing updates/deletes), versioned canonical features (`normalized_record`), stable entity IDs (`patient_entity`), active/historical assignments (`record_entity_link`, enforcing one active link per record via partial unique index `uq_active_link_per_record`), and an append-only audit/review log (`match_decision`).

Five partial/expression B-tree indexes ([db/indexes.sql](db/indexes.sql)) match the five blocking predicates in [db/candidates.py](db/candidates.py): `(phone_suffix, birth_year)`, `(family_key, birth_year)`, `(dob, given_key)`, `(member_suffix, family_key)`, and `(left(given_name_norm, 1), family_key, birth_year)`. Partitioning is omitted because cross-partition blocking queries would add complexity without measured benefit at `200k` scale.

Measured `EXPLAIN (ANALYZE, BUFFERS)` on `140,000` bootstrapped records ([reports/candidate_index_plans.json](reports/candidate_index_plans.json)):
- **Before candidate indexes:** `Gather` + parallel `Seq Scan` on `normalized_record` (`2,807` buffer blocks, **`20.457 ms`**).
- **After candidate indexes:** `BitmapOr` Index Scan + `Bitmap Heap Scan` (`21` buffer blocks, **`0.191 ms`** — **107× speedup**, **99.3% fewer blocks**).

## Checks

```powershell
python -m pytest -q
python -m compileall -q app data db eval ui
```

*(If Windows `%TEMP%` permissions block pytest `tmp_path` fixtures, run `python -m pytest -q --basetemp=D:\temp_pytest`.)*

These checks cover deterministic data operations, normalization, grouping, evaluation, source adaptation, and mocked API integration. Schema initialization, 140k-row bootstrap, and `EXPLAIN (ANALYZE, BUFFERS)` index plans were verified against PostgreSQL 17 (`postgres:17-alpine`).

## Contributor

- **@kamaladhi** — sole contributor across synthetic data generation and household splitting, normalization/blocking/feature engineering, rules & `HistGradientBoosting` matcher with entity-disjoint CV, guarded clustering, evaluation & ablations, PostgreSQL schema/indexes/query plans, FastAPI service, and Streamlit workbench.

## Project documentation

- [Architecture and data model](docs/ARCHITECTURE.md)
- [API and workbench guide](docs/API.md)
- [Evaluation protocol and limitations](docs/EVALUATION.md)
- [Frozen synthetic results](docs/SYNTHETIC_RESULTS.md)
- [Known limitations](docs/LIMITATIONS.md)
- [Runbook](docs/RUNBOOK.md)
- [Synthetic data documentation](DATA.md)
- [AI usage and verification notes](AI_USAGE.md)
