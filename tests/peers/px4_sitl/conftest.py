"""Shared fixtures and skip hook of the PX4 Software In The Loop (SITL) peer's tests."""

from pathlib import Path

import pytest

from nexus_uav._src.peers.px4_sitl import checkout

_DEFAULT_AIRFRAMES = ("none_astro_max",)


def _missing_airframes_reason(tree: Path | None, airframes: tuple[str, ...]) -> str | None:
    """Return a skip reason if ``tree`` is missing or lacks any airframe in ``airframes``."""
    wanted = airframes or _DEFAULT_AIRFRAMES
    folder = None if tree is None else tree / "ROMFS" / "px4fmu_common" / "init.d-posix" / "airframes"
    if folder is not None and all(any(folder.glob(f"*_{name}")) for name in wanted):
        return None
    names = wanted[0] if len(wanted) == 1 else f"{', '.join(wanted[:-1])} and {wanted[-1]}"
    noun = "airframe" if len(wanted) == 1 else "airframes"
    return f"needs docker and a PX4 tree on this machine, the pinned checkout or commit, carrying the {names} {noun}"


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip a ``px4_sitl`` test unless the local PX4 tree carries its required airframes."""
    markers = list(item.iter_markers("px4_sitl"))
    if not markers:
        return
    airframes = tuple(dict.fromkeys(str(arg) for marker in markers for arg in marker.args))
    if reason := _missing_airframes_reason(checkout.tree(fetch_missing=False), airframes):
        pytest.skip(reason)


@pytest.fixture(scope="module")
def px4_tree() -> Path:
    """The local PX4 tree verified by the ``px4_sitl`` setup hook, resolved before per-test cache resets."""
    tree = checkout.tree(fetch_missing=False)
    assert tree is not None
    return tree


@pytest.fixture(scope="module")
def px4_vehicle(tmp_path_factory) -> str:
    """The fixture vehicle a real PX4 flies, written once for the module: PX4 declared on airframe `astro_max`, and
    the four sensors it reads at the shipped vehicle's rates, the Inertial Measurement Unit (IMU) each tick, the
    magnetometer at 100 Hz, the barometer at 50 Hz and the Global Positioning System (GPS) at 30 Hz, so PX4's
    estimator converges and it arms. A run flies it in the fixture scene.
    """
    pytest.importorskip("pxr")
    from tests.usd import sensor_vehicle as sv

    sensors = (
        sv.prim("Imu", "NexusImuAPI")
        + sv.prim("Mag", "NexusMagAPI", "float nexus:rate = 100")
        + sv.prim("Baro", "NexusBaroAPI", "float nexus:rate = 50")
        + sv.prim("Gps", "NexusGpsAPI", "float nexus:rate = 30")
    )
    return sv.vehicle(tmp_path_factory.mktemp("px4_vehicle"), sensors, px4=True)
