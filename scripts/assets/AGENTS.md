Hosted assets are content-addressed, and `hosted_url` in [`resolver.py`](../../nexus_uav/_src/assets/resolver.py) states
the scheme. The bucket behind the published base is a setting, `$NEXUS_BUCKET`, rather than a
line here, so no checkout carries an account's name.

- A sibling module imports as `from scene_root import …`: the script's folder is on the path.
- Uploads are **manual**: [`prepare_asset_upload.py`](prepare_asset_upload.py) uploads nothing, and its docstring gives the
  steps and the commands.
- A vehicle re-pin that changes a flown value changes the per-GPU trajectory hashes in
  [`test_stages.py`](../../tests/build/test_stages.py). It's a `gpu` test: it skips without CUDA, and it fails gpu-pytest on
  a GPU model with no recorded hash. Record the local GPU's hash from
  the failing test, and the A10G's from the `gpu-pytest` log of a pull request that carries the
  `gpu` label.
