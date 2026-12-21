<img alt="The nexus logo: flight stack simulation with Newton" src="https://breuerpeter.github.io/nexus/assets/lockup-banner.svg" width="100%">

<br />
<br />

[![PyPI](https://img.shields.io/pypi/v/nexus-uav.svg)](https://pypi.org/project/nexus-uav/)
[![Docs](https://img.shields.io/badge/docs-breuerpeter.github.io-blue.svg)](https://breuerpeter.github.io/nexus/)

[![lint](https://github.com/breuerpeter/nexus/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/breuerpeter/nexus/actions/workflows/lint.yml)
[![cpu-pytest](https://github.com/breuerpeter/nexus/actions/workflows/cpu-pytest.yml/badge.svg?branch=main)](https://github.com/breuerpeter/nexus/actions/workflows/cpu-pytest.yml)
[![gpu-pytest](https://github.com/breuerpeter/nexus/actions/workflows/gpu-pytest.yml/badge.svg?branch=main)](https://github.com/breuerpeter/nexus/actions/workflows/gpu-pytest.yml)
[![docs](https://github.com/breuerpeter/nexus/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/breuerpeter/nexus/actions/workflows/docs.yml)
[![codecov](https://codecov.io/gh/breuerpeter/nexus/branch/main/graph/badge.svg)](https://codecov.io/gh/breuerpeter/nexus)

[![Newton](https://img.shields.io/badge/Newton-1.9.0-76b900.svg)](https://github.com/newton-physics/newton)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-3.1.0-76b900.svg?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab)
[![Rerun](https://img.shields.io/badge/Rerun-0.41.0-1a1a1a.svg?logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAJb0lEQVR4Aa1Xa4xdVRX%2Bztn7nHPf986D6TQtdKjQWCgKFSEGSWrAkAZ%2BEMVqjA9ICL9QQX%2BYmJiYGIM%2FTIgkRvxh0OA7KgU1xvhIH2gLKK0QtA%2Bhr5lOOzPtfd97nvv4rX3HiZdaTIwns%2Bfcc87ee631rW89tgNei4uPzeWZ91QG98bcQcPARZYDKQffIbXPDozD3wbgH3I49p3D344jTw5nGf43UHzn8kOew75J%2BCWWYVx4fF9FvHsqiB69ev2jJ53hicfmUpUccvK8ISscI1I5cmPvueJ2novcdUWSFWwcEctHPsmVOyNprtwNRRpj38Pka7dEeRi6PjrwrUEVpK2Sh5u0MeHjjus2Uu0jyhVSbpJBI%2BMqsSjm7yFtSo1rLbfoGMcKl61kVmRtptVWPUARESVI6BwF2l%2FLQpSHAxR6bdQrBQzLRSSu1%2FCy9CnN%2BfcarddgiozCkIqEoMZm9E6EpjkFQ1yiLKwCvwWKEl1rvQBkqG5uFfFECaKo8gIBrGCiHGEjVoCj51GoBCheVUde8G%2FUApebZii4OQITwslFQE5BFOBqa7XDjSzszsjLOUa%2BjcVyvvb43RWX%2FUsZUdm6kzvxHhP6NkpYLjcwM9NH9OdF6KU%2BvGsnGzoPUzgRbeNwNXcIPHsXUPM4tP5NXTVyp6Jtjozc8qFqUgt6TEUdy7jc3kVheocKJFBkctC5iOpMFZ1KHdGGSeiFDgYvn4N%2FcQhtOhHyATcKM3EeHF%2BGhlujr6YaQDdEdjGy8FuOC%2BbiaApamJpGmTj4y11ajNEMQcAIGTM7R%2Fku1LoJ6NfOor4pQjzTgN42C%2B9UF%2BEry1SgFSNrhzC9CJP3PynxxQDIkcwfhdr3DRTe8TEE77xlxOoRqdeu2r7Pw2%2Fs4Jydl35cjZPkwgJ6f%2BO%2BG%2BsIXzqL4Dqy6so6Cu%2BeRXS6DZ11aGEzRHpxAMcrrS4D9PotUFsfQnHbrbjcVdhwHwo37MBbXUFpCwXtRHzmZ9yzgsH%2BM1wTwp%2Bro7R9Bq4V3uK4MBxbqMoV1G669S03v0Q4IU8Hw0vm1W57P5zgDuTMYqrqo7f3DMLD561C5EAM046QNqPLycHwyF8RnXoVWdS1zG7cdT%2FcYnnte7w4j%2BZvvgOnsESCJsiGir7fgsaduxDMzNo5U%2Fd8CEs%2F6UE19gOncnT2zqN8MxFIiUBGJdJO8h%2BFX%2Fjh1%2Bi7r0PNHYcqHYE3NTUmvPmnPejt%2Bwr8TU10Tnew8koP4XIfwcQxtJ%2F5Ii4cPLA2d2bXAxi0roF3ZQ1RO0P%2F8Ao5QAWSboIwci4RvvKDbyL9x0ESgt8Ki8jCOTQ%2B%2FpG179HZs4hf%2By68eoBDT5zBkjuFjGEqO00fvICbdjKSnv8WhnObUZxdZ9esf%2FARHP%2FsR1kQiugvMQzTdowkBHomGBOeZ9TwwF44SRdL5xQ2Mu35V799bM75555G7eb11LSLGz9YYxmIIdVKoihPmE%2FKGpUri1j86few%2BeHP2TW6VGK29eEwPySJho76BmHmoafrY5v3Xz%2BO%2FunzNuGsmEmsW%2BmQNONuKk2uR%2FdQ1UagTQ32n3BxNVu2mbRaOYo1NbYuTZhPUs3aE0D3U%2BZ8p4ieP64AszN6SWDrQBQESFYYOpEZmzO96xP4X640ZvbMWG88H7pLy0MnQMctj03KHIWWbtjCkkpF7LCyxfi%2FXHHmstBJlfWg25rtgVtAT1XGJhlHU4G6FGbEVLBtSigaPTanffQIWgsrkOJr8z9%2F2dbEGblBGhhJz8V0YAubVLZY%2BRgmrLiUOdBUoEMhkUMOeNWxzaVpuOhNoMQKKb%2BbegJ1VRqfkxi0v%2F0YprdWEJ3pElpbO20nJET0Jph0Wg462%2B%2B2USBKiiKRG6BH%2Fw%2FdInRLVZFSq677ps3pgi55kZIj0pZJkzExGOfA1LbrcGbbDoSL%2B3FyuYw%2F1m5DW9WgGA3bo1fxrv4JLBWvxx2fepCV3F1b9%2FKz%2BxAyCoaambDt1WGUpgvGEZCuqMnNQsen1h6itIDs8EkUfvxrbP%2FwzrV513%2F6YRz9%2FgwKZ5%2FFPYPfIWFD4%2BYpQkI8P3kr3vuFz4wJX3hjCSlbgGZpms1KDi3sF1%2F130xCKtWhcrEpIFQFFKit%2BPbg7ueJjodbdt1p53lsr7Y99Em0774LC4f%2Bjog5IaiXsOmaDbjihq1jex55ZR7Pf%2FkJFN0E5%2FxZXDN4XUhYs92L%2BGWMhIR9oMsSDuzffBLRQ0n1qXWKF3bvt758z3071ubXN8zacbnrL3tfw4tP%2FgiaYLxQvQWz4SKmQvYDfVrmcdOEAv79yleHMKqSsG6z6fNNxGbD2IRz4BkiQdfc%2FoHb8N%2BuF3%2F5Al56%2BjkYdlaH6tuxcTiPucEpdGm8FiamkkKJ789%2FexLCYulqWhd7LJUZQy9C2QzhpzFKaX%2FUN8r5gF30nt0H0WQpn5ydtPlCXCnhl%2FKekEMicOV8F61f%2FcIS%2Blh1C%2Bb6J7EpPI0On%2FdcsQPOzkcO5DpLEOTRqO%2Bn2T4RKWYDVLIehfYQZJFFqZgxdbDzVVlsEet6NRvCQjHN%2Fk9zjmafKCSUPSQ%2FiyJLpfU47W%2FA24ZvYDMjo0Vu%2FX76fThWuVYQKMClj0MWo0Iui7nEwiz9PptsJqiIczSFSncrWd4jiaTf15wr7bxhGA84YnbUidxVkdHDyGECy3gg8YjwJkJ%2BVbiAc4VZ%2FIHCT1TnUAtb3Jd%2BTAV4LkipQMBsJ41nxhKsEciRxLpEezwR0DqpN%2BKGqiEyydBC7xIhRYV9IUc%2BhEla1gAhsvwvJ32U8wFOFK%2FCvunbsVicRTXqYTOV0gMnaDHVNEbHDvpfjY5emfHgaELKBGSTrCPnQ2XPgVUzQD%2Fu8iwR0nUjJESQyiV7GKnlVDy3CUnOEs1gCq%2F61%2BFI43q06Pt63MHVvRO4Il6iArp8WJlkh%2BDg0UIRol05RLKt4shWDykp4ZfzncpSGx0pz4sDQu2u5n8hoLHzlc2iCcM05QhJ8p5XQZ9pXJE%2Fs8Pz2DiYx2Tc5Df%2FWZ0HzgNRVjyUmqyRigVUQkgm5z7HSS3BhM1JbsFGwHCUhsLluU%2Bxrjt8Tli4EiariPeYmVO4ImtEIXta4p7romVa3sR02mREhVj2p1oDTz9i%2B7C5LzXnCN%2FjKjP3CowOw0%2FOdtIViYB8NSkoZ6SgT2gLDE8hl4SqzZyrKDjO6BArx3Q5aXuyZjXKFO9UrNX0Jg6HxYkH9nx168l%2FAnmCoXr8L2ceAAAAAElFTkSuQmCC&logoColor=white)](https://rerun.io)
[![Python](https://img.shields.io/pypi/pyversions/nexus-uav.svg)](https://pypi.org/project/nexus-uav/)

Built on [Newton](https://github.com/newton-physics/newton), [Warp](https://github.com/NVIDIA/warp)
and [OpenUSD](https://openusd.org/), nexus lets you develop drone subsystems and test them as part of
the full flight stack.

## What nexus adds to Newton

- **One deterministic loop.** Each tick runs the sensors, the flight stack and Newton's step, always in
  that order. On a GPU the tick replays as CUDA graphs. On CPU a flight with the Proportional Integral
  Derivative (PID) controller repeats bit for bit, which a CI gate checks.
  [Execution](https://breuerpeter.github.io/nexus/design/execution/)
- **Components you can swap.** Sensors, estimators, guidance, controllers, command elements, actuators
  and force elements fill fixed roles under one contract. Write your own, declare it in the vehicle's
  Universal Scene Description (USD) file beside Newton's physics, and the loop runs it as it runs the
  shipped ones.
  [Your own component](https://breuerpeter.github.io/nexus/guide/your-own-component/)
- **PX4 in lockstep.** PX4 Software In The Loop (SITL) flies the vehicle in MAVLink lockstep with the
  loop. QGroundControl and offboard scripts connect through the run's links.
  [Running SITL flights](https://breuerpeter.github.io/nexus/guide/running/)
- **RTX sensors in the loop's process.** A vehicle that declares a camera or lidar renders it with
  ovrtx in the run's own process, at the poses of the tick that asks for the frame. The extra
  `nexus-uav[rtx]` installs the renderer. [RTX cameras and lidar](https://breuerpeter.github.io/nexus/guide/running/#rtx-cameras-and-lidar)
- **One vehicle file, three uses.** PX4 flies the vehicle's USD file in CI, Isaac Lab trains a policy on
  the same file, and the design examples take gradients through Newton from it. A catalog pins each
  vehicle and scene by its hash. [Examples](https://breuerpeter.github.io/nexus/examples/)
- **Every tick recorded.** The Recorder keeps every row of a run, and a `RecordingSink` such as
  `RerunRecordingSink` writes it out. [Logging](https://breuerpeter.github.io/nexus/reference/api/logging/)

## Installation

The framework requires **Python 3.12** and **Linux**. It runs on a **CUDA-capable GPU** and, without
one, on the CPU. GPU runs need a Turing-architecture or newer GPU with an NVIDIA R580-series or
newer driver, as required by Warp 1.18 and later. It ships on PyPI. Install it with `uv`, which
fetches Python 3.12 if the machine lacks it.
If you don't have `uv`, [install it](https://docs.astral.sh/uv/getting-started/installation/) first:

```bash
uv venv --python 3.12
uv pip install 'nexus-uav[px4,rerun]'
```

Base `nexus-uav` ships the headless physics and simulation core. Optional extras add integrations on demand.
`px4` adds `pymavlink` and Docker peers for PX4 Software In The Loop (SITL), and `rerun` adds Rerun `.rrd`
recording and ULog merging. `policy` adds PyTorch, `examples` adds jerk-limited trajectories, and
`acados` adds Nonlinear Model Predictive Control (NMPC) code generation. `rtx` adds the RTX sensors'
renderer, `replay` adds ULog replay into PX4, `s3` adds `s3://` catalog fetches, and `all` installs
`px4`, `rerun`, `policy`, and `examples`.

## Quickstart

Run the command-line tool with a vehicle and a scene using `nexus-uav[px4]`. `quad` declares PX4 as its controller, and `empty` is flat ground:

```bash
uv run nexus run --vehicle quad --scene empty
```

Run a self-contained example using `nexus-uav[examples]` or `nexus-uav[all]`. Every example records a Rerun `.rrd`, and `--list` names them:

```bash
uv run -m nexus_uav.examples sampling_mpc
```

The decoupled SITL flight workflow, nexus plus PX4 SITL plus QGroundControl, with the
port map, lives in [Running a SITL flight](https://breuerpeter.github.io/nexus/guide/running/).

## Documentation

The full docs, with the design, the guide, the examples and the API reference, are at
**<https://breuerpeter.github.io/nexus/>**.

## Contributing

Contributions are welcome. See [Contributing](https://breuerpeter.github.io/nexus/guide/contributing/)
for setup and the conventional-commit / pre-commit workflow, and
[Conventions](https://breuerpeter.github.io/nexus/design/conventions/) for the rules on contracts and names.

## License

Licensed under the [Apache License 2.0](https://github.com/breuerpeter/nexus/blob/main/LICENSE). © 2026 Peter Breuer

The hosted vehicle and scene assets other than `quad` and the Astro photograph in the banner aren't Apache-licensed. See [License](https://breuerpeter.github.io/nexus/license/).
