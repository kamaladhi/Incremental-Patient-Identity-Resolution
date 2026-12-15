# Synthetic data documentation

## Source and licence

Generated locally by this repository's seeded Python generator. It uses Faker's en_IN locale for synthetic names and addresses; no patient, customer, or company records are used. Faker is MIT-licensed. Generated records are artificial and are not representative clinical data.

## Fields

The record file contains record ID, source system, source record ID, record date, given/family names, DOB, gender, phone, address, partial member number, and an optional source-specific field. Ground-truth entity IDs, corruption labels, and cohort labels are written separately under the ignored ground-truth output directory.

## Generation and split

Run the generator and entity-level split scripts from the repository root. Defaults are 100,000 latent entities and 200,000 source records, seed 42 (`285,842` corruption events across correlated moves, identity typos/nicknames/swaps, multi-field omissions, and year-only/ambiguous/missing DOBs). The split uses seed 420 and targets 70% train, 10% development, and 20% sealed test, keeping household groups together so twins and family lookalikes are not separated across splits while preserving exact 140,000 / 20,000 / 40,000 record counts.

All records for an entity (and its household group) remain in one split. Cohort labels (`shared_household`, `common_surname`, `family_lookalike`, `twin_lookalike`, `sparse`) are stored only in `cohorts.csv` under `data/ground_truth/` for diagnostic slicing. The matcher consumes only the records files; the evaluation code owns the separate truth files.

## Known limitations and biases

The generator uses a limited locale and an explicit corruption model. It does not reproduce real patient populations, clinical data quality, or all name/transliteration patterns. Household addresses, shared household phone numbers, and twin-like negatives are deliberately overrepresented as stress cases. Report performance by scenario and do not generalize synthetic results to real clinical use.

