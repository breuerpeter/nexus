The source of the `mkdocs` site. `exclude_docs` in [`mkdocs.yml`](../mkdocs.yml) keeps this file out of the site, and
every other `.md` here is a page.

- **Benchmark trends.** [`javascripts/bench-trends.js`](javascripts/bench-trends.js) draws the Benchmarking page's
  trend panels from the public asset host's bench feed with open cross-origin access, showing a note when offline.
- **Vocabulary and concepts.** Root [`GLOSSARY.md`](../GLOSSARY.md), rendered via [`design/glossary.md`](design/glossary.md),
  holds pure domain vocabulary with no implementation details. [`design/concepts.md`](design/concepts.md) defines live
  system contracts once, and other design pages link to its entries. A change that adds, renames, or removes a live
  concept updates `design/concepts.md` and [`Retired.yml`](../.vale/styles/Project/Retired.yml), the rule that flags
  retired words, in the same pull request. Wait to retire terms still live on `main` until code removes them.
- **Decision records.** Settled decision records live under [`adr/`](adr/) as `NNNN-slug.md` and
  appear in order under `Design` in [`mkdocs.yml`](../mkdocs.yml).
- Headings are sentence case. Vale's `Google.Headings` rule in [`.vale.ini`](../.vale.ini) checks them, with proper nouns in [`accept.txt`](../.vale/styles/config/vocabularies/Names/accept.txt).
