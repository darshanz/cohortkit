# Cohort Rule Extractor

A lightweight Python package for extracting cohort-selection criteria from
biomedical full-text articles in NXML format.

The extractor is built for offline use. It combines article parsing, local rule
modules, optional registry lookup, and optional local model fallbacks.

![CohortKit architecture](img/architecture_cohortkit.png)

For each article, `CohortCriteriaExtractor` returns a dictionary with:

```text
pmcids
conditions
study_type
sex
minimum_age
maximum_age
eligibility_criteria
```

Missing fields are normalized to `Not Specified`.

## Install

From the repository root:

```bash
python -m pip install -e . --no-build-isolation
```

If build dependencies are available normally:

```bash
python -m pip install -e .
```

## Python API

```python
from cohortkit import CohortCriteriaExtractor

extractor = CohortCriteriaExtractor("config/default_config.yaml")
result = extractor.extract_from_file("data/PMC_NXML_Archives/PMC1766565.nxml")

print(result["eligibility_criteria"])
```

The config path is optional. Without a config file, the extractor runs with its
default rule-based behavior.

## Command Line

After installation, the package provides:

```bash
cohortkit-extract \
  --input-dir data/PMC_NXML_Archives \
  --output outputs/article_predictions.csv \
  --config config/default_config.yaml
```

This processes every `.nxml` file in the input directory and writes a CSV with
the standard output columns.

## How It Works

The extraction flow is:

1. Parse NXML into title, abstract, keywords, sections, identifiers, and
   eligibility-like text.
2. Try an optional local registry lookup using trial IDs, PMIDs, DOIs, and title
   signals.
3. Extract age, sex, condition, and study type with deterministic rules.
4. Optionally rank eligibility passages with a local sentence-transformer or
   TF-IDF fallback.
5. Optionally use a local `llama.cpp` compatible model when rule output is
   missing.
6. Normalize all fields to the output schema.

## Package Layout

```text
src/cohortkit/
  extractor.py              # Top-level orchestration
  cli.py                    # cohortkit-extract command
  parsers/
    nxml_parser.py          # NXML -> article sections and identifiers
    text_processor.py       # Text cleanup helpers
  rules/
    age_rules.py
    condition_rules.py
    eligibility_postprocess.py
    sex_rules.py
    study_type_rules.py
  resources/
    registry_lookup.py      # Local registry matching
    dictionaries/*.json
  models/
    llm_fallback.py
    study_type_classifier.py
  selection/
    semantic_eligibility.py
```

## Registry Lookup

The extractor can use a local CSV, JSON, or SQLite registry cache. This is useful
when articles mention clinical trial identifiers and a local registry snapshot is
available.

Example config:

```yaml
registry:
  criteria_path: "registry_criteria.sqlite"
  enable_pmid_reference_lookup: true
  enable_doi_reference_lookup: true
  enable_title_lookup: true
```

Relative paths are resolved from the config file directory.

## Optional Local LLM Fallback

The extractor can use a local `llama.cpp` compatible GGUF model when configured.
This is disabled by default.

Install the optional dependency:

```bash
python -m pip install -e ".[llm]"
```

Example config:

```yaml
llm:
  enabled: true
  model_path: "../models/granite4-340.33M-Q8_0.gguf"
  n_ctx: 2048
  n_threads: 4
  n_gpu_layers: 0
  verbose: false
```

If the dependency or model file is missing, the fallback is skipped and the
rule-based path still runs.

## Optional Semantic Eligibility Selection

Eligibility criteria are often embedded in methods text rather than marked with
a clear heading. The semantic selector can rank candidate paragraphs with a
local sentence-transformer model, or fall back to local TF-IDF scoring.

Install the optional dependency:

```bash
python -m pip install -e ".[semantic]"
```

Example config:

```yaml
semantic_eligibility:
  enabled: true
  model_path: "../models/biobert-sentence-transformer"
  top_k: 5
  min_score: 0.25
  fallback_min_score: 0.08
  fallback_tfidf: true
```

The selector is designed to run from local model files. It does not need network
access during inference.
