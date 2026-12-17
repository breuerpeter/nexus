The Kit render peer, which no class requires: the RTX sensors render in the loop's process,
[`nexus_uav/_src/vehicle/sensors/rtx/`](../../vehicle/sensors/rtx/).

- [`peer-src/`](peer-src/) runs under Kit's Python, shipped as package data. No module imports it, and it imports
  no nexus module, so the `no-kit` contract in [`.importlinter`](../../../../.importlinter) holds for every tier.
- A module in [`peer-src/`](peer-src/) runs as a top-level module in the image, so its name must not shadow a
  Kit package: the Cesium handler is [`cesium_globe.py`](peer-src/cesium_globe.py) because Cesium's extension is the `cesium`
  package.
- The container runs the image [`pin.ref`](pin.ref) names as pulled. Anything the peer needs goes in as a run
  option or a mount, never as a derived image, so an Isaac upgrade stays a change to [`pin.ref`](pin.ref).
- [`scripts/assets/kit_container.py`](../../../../scripts/assets/kit_container.py) starts the same image for the Kit-only asset scripts and
  imports `resolve`, `pull_image`, `_run_options`, `_cesium_mount` and `client` from [`runner.py`](runner.py):
  renaming or moving one of them changes that file too.
- The render link's one definition is [`peer-src/link.py`](peer-src/link.py). The host end,
  [`nexus_uav/_src/rendering/link.py`](../../rendering/link.py), and [`fake.py`](fake.py) run that file by path, so a change to a message
  changes both.
- No secret goes in the peer's environment: Kit prints its whole environment into the console
  at every boot, and the console is a log file. The Cesium ion token rides the setup message.
- The peer answers ready only after every camera product has rendered once. On a machine with a
  cold shader cache the RTX renderer comes up minutes after Kit's boot, and a ready before that
  starves the loop. The console prints the wait every 30 s.
