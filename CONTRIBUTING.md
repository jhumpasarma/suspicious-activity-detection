# Contributing

Thanks for your interest in improving this research prototype.

## Before contributing

- Keep all committed examples and test fixtures synthetic.
- Do not add credentials, production logs, personal data, or client/employer-confidential material.
- Preserve the separation between operational features/scores and synthetic evaluation labels.
- Explain changes to thresholds, weights, feature definitions, or evaluation methodology and update the documentation accordingly.

## Development workflow

1. Create an isolated virtual environment and install `requirements.txt`.
2. Install the project in editable mode with `python -m pip install -e .`.
3. Make focused changes consistent with the existing interfaces and style.
4. Run `python -m unittest discover -s tests -v` and the relevant CLI workflow.
5. Include the command run and its outcome in your pull request. Do not claim production efficacy from synthetic data.

Keep pull requests small and describe the motivation, implementation, validation, and any known limitations.
