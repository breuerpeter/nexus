The source of the `mkdocs` site. `exclude_docs` in [`mkdocs.yml`](../mkdocs.yml) keeps this file out of the site, and
every other `.md` here is a page.

- **Benchmark trends.** A local `mkdocs serve` shows a note in place of the Benchmarking page's
  trend panels, which isn't a fault. [`javascripts/bench-trends.js`](javascripts/bench-trends.js) draws them from the CI bucket's
  bench feed, which the bucket serves to the deployed origin only.
- **Concepts.** [`design/concepts.md`](design/concepts.md) defines each term once, and the other design pages link to
  its entries. A change that adds, renames or removes a concept updates that page and
  [`Retired.yml`](../.vale/styles/Project/Retired.yml), the rule that flags a retired word, in the same pull request.
- Headings are sentence case. [`scripts/check_heading_case.py`](../scripts/check_heading_case.py), a pre-commit hook, checks them.
