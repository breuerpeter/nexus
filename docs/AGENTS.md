The source of the `mkdocs` site. `exclude_docs` in [`mkdocs.yml`](../mkdocs.yml) keeps this file out of the site, and
every other `.md` here is a page.

- **Benchmark trends.** [`javascripts/bench-trends.js`](javascripts/bench-trends.js) draws the Benchmarking page's
  trend panels from the public asset host's bench feed with open cross-origin access, showing a note when offline.
- **Concepts.** [`design/concepts.md`](design/concepts.md) defines each term once, and the other design pages link to
  its entries. A change that adds, renames or removes a concept updates that page and
  [`Retired.yml`](../.vale/styles/Project/Retired.yml), the rule that flags a retired word, in the same pull request.
- Headings are sentence case. Vale's `Google.Headings` rule in [`.vale.ini`](../.vale.ini) checks them, with proper nouns in [`accept.txt`](../.vale/styles/config/vocabularies/Names/accept.txt).
