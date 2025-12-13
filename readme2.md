| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--scenario` | str | `sms` | Optional. Chooses the dataset split strategy (`sms`, `email`, `combined`, or `transfer`). |
| `--token-pattern` | str | Value of `TOKEN_REGEX` from config | Optional. Regex passed to `CountVectorizer` for token extraction. |
| `--max-features` | int | Value of `NB_FEATURES` from config | Optional. Maximum vocabulary size used by the vectorizer. |
| `--lowercase` | str | `true` | Optional. Whether tokens are lowercased before vectorization (`true` or `false`). |
| `--stop-words` | str | `none` | Optional. Stop-word list name (e.g., `english`); use `none` to disable stop-word removal. |

## Example usages

```bash
uv run python scripts/run_pipeline.py
```
Runs the pipeline with the SMS scenario and default preprocessing settings.

```bash
uv run python scripts/run_pipeline.py --scenario email
```
Trains and evaluates using the email-only split.

```bash
uv run python scripts/run_pipeline.py --scenario combined --max-features 1000
```
Uses the combined dataset with a reduced vocabulary cap of 1000 tokens.

```bash
uv run python scripts/run_pipeline.py --token-pattern "([A-Za-z]+)" --lowercase false
```
Overrides the tokenizer to keep alphabetic tokens only and preserves original casing.

```bash
uv run python scripts/run_pipeline.py --scenario transfer --stop-words english
```
Runs the cross-domain (SMS→Email) experiment while removing English stop words.
