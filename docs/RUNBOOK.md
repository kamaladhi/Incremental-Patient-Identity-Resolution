# Local runbook

## First-time setup

```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m data.generate --entities 100000 --seed 42
python -m data.split --seed 420
python -m app.matching.train
```

To verify a quick run before generating the full dataset, use `--entities 100` and run the split. Use a multiple of five so default split rounding is exact.

## Database bootstrap

Start Docker Desktop first, then in PowerShell:

```powershell
docker compose up -d db
$env:DATABASE_URL = "postgresql://valuehealth:localdev@localhost:5432/valuehealth"
python -m db.init
python -m db.bootstrap_history --records data/splits/train_records.csv --model models/pair_model.joblib
python -m db.measure_index_plans
python -m db.create_indexes
```

`bootstrap_history` reads only `train_records.csv` plus the saved model. It creates normalized source rows and linked entities; it does not read train truth. The plan measurement requires candidate indexes to be absent. It records actual before/after plans and creates those indexes; running `db.create_indexes` afterward is idempotent.

The database loader and bootstrap can take time on the full 140,000-record training split. For a small smoke run, generate and split a smaller dataset first, and use its train records.

## Start and inspect services

For local Python processes:

```powershell
python -m uvicorn app.main:app --reload
```

In another terminal:

```powershell
$env:API_BASE_URL = "http://127.0.0.1:8000"
streamlit run ui/workbench.py
```

For Compose, ensure the local model artifact exists, then:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The UI is at `http://localhost:8501`; API docs are at `http://localhost:8000/docs`. Check `GET /health`, `GET /ready`, and `GET /version`. If readiness fails, verify PostgreSQL is healthy and the schema was initialized. If matching returns model unavailable, train the model on the host and check `models/pair_model.joblib` exists.

## Normal demo sequence

1. Generate, split, train, and evaluate development data.
2. Start PostgreSQL and initialize schema.
3. Bootstrap the training split and create candidate indexes.
4. Start API and UI.
5. Upload a small canonical record batch and run matching with persistence enabled.
6. Process the generated provisional source-E file (after generating it with `python -m data.generate_late`) and inspect already-processed, existing-entity, new-entity, and review outcomes.
7. Refresh reviews, inspect the source evidence, and accept/reject a pair.
8. Open an entity through `GET /entities/{id}` and export assignments from `GET /export`.

Change `app/sources/source_e.py`, its fixtures, and this runbook once organizers provide the official format and extra field.

## Shutdown and reset

Stop services with `Ctrl+C` or `docker compose down`. This preserves the named PostgreSQL volume. `docker compose down -v` removes the local volume and all demo data; use only when a fresh database is intended.

Generated data, model files, prediction outputs, and report output are ignored where appropriate. Recreate them from the seeded commands. Commit `predictions/test_predictions.csv` only after the sealed prediction file is frozen and checked against the official submission format.

## Failure handling

- `DATABASE_URL is required`: set `$env:DATABASE_URL` in the current PowerShell session.
- `relation ... does not exist`: run `python -m db.init` against that database.
- `Matching model is unavailable`: run training and check `MODEL_PATH`/the Compose model mount.
- `/match` returns 409 for a mixed linked/unlinked batch: send new data through the incremental path; do not overwrite existing entity decisions.
- Source-E mapping rejects a field/date: update the adapter and tests to match the kickoff specification.
- Query-plan script says indexes already exist: use a clean populated database before applying candidate indexes, or retain existing results and do not drop production indexes for a benchmark.
