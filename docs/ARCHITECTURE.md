# Architecture and data model

## System flow

```mermaid
flowchart LR
  A[Source CSV] --> B[Source adapter]
  B --> C[Normalization]
  C --> D[Multi-pass blocking]
  D --> E[Pair features]
  E --> F[Rules baseline and local classifier]
  F --> G[Guarded cluster grouping]
  G --> H[Entity assignments]
  G --> I[Review decisions]
  H --> J[(PostgreSQL)]
  I --> J
  J --> K[FastAPI]
  K --> L[Streamlit workbench]
  K --> M[CSV export]
```

The classical ML track is used because the inputs are structured identity fields. The model is trained locally from the seeded synthetic data. The project makes no external matching API calls and uses no pretrained language or transformer model.

## Matching flow

1. A source adapter converts source-specific field names and date formats to the canonical record shape.
2. Normalization standardizes names, dates, phone numbers, partial member identifiers, and missing values while retaining quality flags.
3. Five deterministic blocking passes create candidate pairs. Pair comparison is limited to those pairs rather than every possible pair.
4. Comparison features include exact and fuzzy name evidence, phonetic family key, DOB agreement and conflicts, phone/member evidence, gender, address, and missingness.
5. A rules score is the transparent baseline. A local HistGradientBoosting classifier estimates pair agreement; the threshold is selected on development data.
6. Cluster grouping processes stronger edges first and checks hard lookalike conflicts and weak bridges before joining components. Uncertain or conflicting pairs enter a review queue.
7. When requested, a database transaction creates stable database entity IDs, current record links, accepted match events, and pending review events.

The returned model score is a pair score. It is not a calibrated probability unless the training report explicitly establishes calibration; the current training pipeline keeps the raw model when its calibration candidate does not improve the chosen calibration checks.

## Database choice and constraints

PostgreSQL fits this relational workload: candidate records connect to source rows, normalized attributes, entities, active links, and decisions. Transactions keep the current assignments and audit events together. SQL is preferred over NoSQL because referential integrity, uniqueness, and transaction behavior are central to the demonstration.

| Table | Purpose | Important safeguards |
|---|---|---|
| `source_record` | Immutable source payload and source key | Unique `(source_system, source_record_id)`, required IDs, update/delete trigger |
| `normalized_record` | Versioned derived fields | One row per source record, DOB quality and birth-year checks |
| `patient_entity` | Stable entity identity and status | Identity primary key and constrained status |
| `record_entity_link` | Current and historical record-to-entity links | Partial unique index permits one active link per record |
| `match_decision` | Accepted automatic events and pending/resolved review events | Score/status checks and foreign keys |

Candidate B-tree indexes match the exact blocking predicates: phone suffix plus birth year; family key plus birth year; DOB plus given-name key; member suffix plus family key; and given-name initial plus family key and birth year. They are applied after loading representative rows. The query-plan script captures actual before/after plans without forcing an index. Partitioning is disabled: no measured need has been established, and it could split true candidates across partitions.

## Interfaces and state ownership

- `app/matching` contains pure normalization, blocking, feature, model, grouping, and incremental policy code.
- `app/sources` contains the source-specific adapters. Source E is explicitly provisional until its kickoff schema is known.
- `data` creates, splits, and ingests synthetic data. Truth files are not used by matching or bootstrap history.
- `db` owns SQL schema, persistence, candidate retrieval, review operations, and query-plan evidence.
- `app/main.py` exposes FastAPI routes; `ui/workbench.py` calls those routes and does not access PostgreSQL directly.
- `eval` predicts without truth and separately evaluates saved predictions against labels.

## Scaling limits and known boundaries

- The in-memory batch matcher is intended for the challenge data and moderate uploads; the API caps a request at 10,000 records. Initial history bootstrap uses a CLI to avoid sending a large batch through HTTP.
- Blocking prevents all-pairs comparison, but a common or missing blocking key can still create large candidate buckets. Bucket caps and candidate statistics should be monitored.
- The API and Streamlit demo have no user authentication, authorization, rate limits, or production PHI protections. They are for local synthetic-data demonstration only.
- The source-E adapter assumes a placeholder schema; it must be replaced and tested with the official kickoff definition.
- A real PostgreSQL and Docker Compose run is required before claiming database/runtime integration has been verified.
