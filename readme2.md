## CLI Arguments

| Argument          | Type | Default value                          | Possible values                                    | Description                                                    | Notes                                                                                                                                                                                                                                                                                    |
| ----------------- | ---- | -------------------------------------- | -------------------------------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--scenario`      | str  | `sms`                                  | `sms`, `email`, `combined`, `transfer`             | Selects which dataset split to load.                           | `sms`: train/test within SMS dataset.<br>`email`: train/test within Email dataset.<br>`combined`: train/test on SMS∪Email mixed together.<br>`transfer`: train on SMS, evaluate on Email (cross-domain).                                                                                 |
| `--token-pattern` | str  | `TOKEN_REGEX` from config (`r"(\S+)"`) | Any CountVectorizer-compatible regex               | Regex used to extract tokens before vectorization.             | Needs to be a valid Python regex understood by `CountVectorizer`. Adjusting it changes how the vocabulary is built.                                                                                                                                                                      |
| `--max-features`  | int  | `NB_FEATURES` from config (`5000`)     | Positive integer                                   | Caps the vocabulary size fed to the vectorizer.                | Smaller values speed up training but may drop rare tokens; larger values keep more vocabulary terms.                                                                                                                                                                                     |
| `--lowercase`     | str  | `true`                                 | `true`, `false`                                    | Controls whether tokens are lowercased prior to vectorization. | Parsed as text then converted to boolean internally (`true` → lowercase, `false` → keep original casing).                                                                                                                                                                                |
| `--stop-words`    | str  | `none`                                 | `none`, or a supported list name (e.g., `english`) | Selects which stop-word list (if any) to remove.               | Use `none` to disable stop-word removal. Any other value is passed directly to `CountVectorizer`'s `stop_words` parameter.                                                                                                                                                               |
| `--optimize`      | flag | `false`                                | (flag only)                                        | Enables the predefined hyperparameter search.                  | Optimization runs cross-validation **only on the TRAIN split**, exploring a fixed grid of vectorizer + model parameters. The reported “Best mean CV F1” reflects training-set CV; the “Test F1” is computed afterward on the held-out TEST split using the retrained best configuration. |

## Example Commands

### Basic usage

```bash
uv run python scripts/run_pipeline.py
```

Run the default SMS scenario with config defaults.

```bash
uv run python scripts/run_pipeline.py --scenario email
```

Evaluate the pipeline on the email-only split.

### Custom preprocessing

```bash
uv run python scripts/run_pipeline.py --token-pattern "(?u)\\b[A-Za-z]{3,}\\b"
```

Use a regex that keeps alphabetic tokens of length ≥3.

```bash
uv run python scripts/run_pipeline.py --max-features 2000 --lowercase false
```

Limit the vocabulary to 2 000 terms while preserving original casing.

```bash
uv run python scripts/run_pipeline.py --stop-words english
```

Remove English stop words during vectorization.

### Scenario comparisons

```bash
uv run python scripts/run_pipeline.py --scenario combined
```

Train/test on the merged SMS+Email dataset.

```bash
uv run python scripts/run_pipeline.py --scenario transfer --stop-words english
```

Train on SMS, evaluate on Email, removing English stop words.

### Optimization runs

```bash
uv run python scripts/run_pipeline.py --optimize
```

Search the predefined grid on the SMS scenario, then evaluate the selected model on the SMS test split.

```bash
uv run python scripts/run_pipeline.py --scenario email --optimize
```

Run the same optimization workflow but using the email-only train/test split.

```bash
uv run python scripts/run_pipeline.py --scenario combined --optimize --max-features 4000
```

Constrain the vocabulary cap to 4 000 while letting the optimizer choose the best vectorizer/token-pattern combination from its limited grid.

### Global performance by scenario (CountVectorizer, Logistic Regression)

| Scenario               | Accuracy | Precision | Recall | F1-score   | TP   | FP   | FN  | TN   | Feature dim |
| ---------------------- | -------- | --------- | ------ | ---------- | ---- | ---- | --- | ---- | ----------- |
| SMS                    | 0.9826   | 0.9667    | 0.8923 | 0.9280     | 116  | 4    | 14  | 900  | 5000        |
| Email                  | 0.9716   | 0.9560    | 0.9477 | 0.9518     | 326  | 15   | 18  | 803  | 5000        |
| Combined               | 0.9781   | 0.9712    | 0.9262 | **0.9482** | 439  | 13   | 35  | 1709 | 5000        |
| Transfer (SMS → Email) | 0.6163   | 0.4240    | 0.8300 | **0.5613** | 1426 | 1937 | 292 | 2154 | 5000        |

### SMS experiments – preprocessing and optimization comparison

| Run                           | token_pattern | max_features | lowercase | stop_words | Accuracy | Precision | Recall | F1-score   | Train time (s) |
| ----------------------------- | ------------- | ------------ | --------- | ---------- | -------- | --------- | ------ | ---------- | -------------- |
| sms_count_5000 (baseline)     | `(\S+)`       | 5000         | True      | none       | 0.9826   | 0.9667    | 0.8923 | **0.9280** | 0.0665         |
| sms_count_5000 (no lowercase) | `(\S+)`       | 5000         | False     | none       | 0.9807   | 0.9661    | 0.8769 | 0.9194     | 0.0666         |
| sms_count_5000 + stopwords    | `(\S+)`       | 5000         | True      | english    | 0.9845   | 0.9524    | 0.9231 | **0.9375** | 0.0709         |
| sms_count_2000 (optimize)     | `\b\w+\b`     | 2000         | True      | none       | 0.9845   | 0.9524    | 0.9231 | **0.9375** | 0.0709         |

### Optimized runs (cross-validation on train set)

| Scenario            | token_pattern      | max_features | Accuracy | Precision | Recall | F1-score   | Train time (s) |
| ------------------- | ------------------ | ------------ | -------- | --------- | ------ | ---------- | -------------- |
| Email (optimize)    | `\b[A-Za-z]{2,}\b` | 10000        | 0.9707   | 0.9669    | 0.9331 | **0.9497** | 5.80           |
| Combined (optimize) | `\b[A-Za-z]{2,}\b` | 10000        | 0.9745   | 0.9707    | 0.9093 | **0.9390** | 15.31          |
