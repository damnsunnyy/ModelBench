# Contributing

## Development setup

Python 3.10 or newer is supported.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

On Windows PowerShell, activate with `.venv\\Scripts\\Activate.ps1`.

## Engineering expectations

- Keep preprocessing inside scikit-learn pipelines so statistics are learned from training folds only.
- Preserve deterministic seeds and record any change to split or metric semantics.
- Add regression tests for data validation, evaluation, and report serialization.
- Never commit private datasets, generated reports containing sensitive data, or model artifacts without an explicit reason.
- Update the README when CLI flags, output formats, or privacy behaviour changes.

## Pull requests

Describe the behaviour change, include a test command and its result, and explain any effect on evaluation methodology.
