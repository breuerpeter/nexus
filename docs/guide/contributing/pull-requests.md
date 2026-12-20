# Pull requests

- Use [conventional commits](https://www.conventionalcommits.org/): `type(scope): description`
- Run `uvx pre-commit run -a` before committing. It runs ruff lint and format, and typos
- The GitHub Actions workflows in `.github/workflows/` check PRs
- Vale checks the prose lines you add, which are the Markdown and the comments and docstrings in Python. See [Prose lint](documentation.md#prose-lint).
- `ci.yml` plans Tier 1 CPU and Tier 2 GPU legs automatically from the diff via `scripts/ci/ci_scope.py` with no manual `gpu` label. On a pull request from a fork, Tier 2 GPU runs wait for maintainer approval in `fork-gpu.yml`.
