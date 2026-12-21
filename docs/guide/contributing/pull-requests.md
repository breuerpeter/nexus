# Pull requests

- Use [conventional commits](https://www.conventionalcommits.org/): `type(scope): description`
- Run `uvx pre-commit run -a` before committing. It runs ruff lint and format, and typos
- The GitHub Actions workflows in `.github/workflows/` check PRs
- Vale checks the prose lines you add, which are the Markdown and the comments and docstrings in Python. See [Prose lint](documentation.md#prose-lint).
- `ci.yml` plans Tier 1 CPU and Tier 2 GPU legs automatically from the diff via `scripts/ci/ci_scope.py` with no manual `gpu` label. Fork pull requests run Tier 0 and Tier 1 automatically. GPU-scoped fork changes fail closed in `ci-gate` until a maintainer verifies them from a same-repo branch.
