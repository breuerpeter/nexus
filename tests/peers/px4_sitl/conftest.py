"""Shared fixtures and skip marks of the PX4 Software In The Loop (SITL) peer's tests."""

from pathlib import Path

import pytest

from nexus_uav._src.peers.px4_sitl import checkout

# The tree the run would fly, with no fetch: the checkout the pin names, or the pinned tree once a run fetched it.
PX4_TREE: Path | None = checkout.tree(fetch_missing=False)
_AIRFRAMES = None if PX4_TREE is None else PX4_TREE / "ROMFS" / "px4fmu_common" / "init.d-posix" / "airframes"


def needs_px4_tree(*airframes: str) -> pytest.MarkDecorator:
    """Skip a real-PX4 test unless the local PX4 tree carries each requested airframe."""
    wanted = airframes or ("none_astro_max",)
    missing = _AIRFRAMES is None or any(not any(_AIRFRAMES.glob(f"*_{name}")) for name in wanted)
    names = wanted[0] if len(wanted) == 1 else f"{', '.join(wanted[:-1])} and {wanted[-1]}"
    noun = "airframe" if len(wanted) == 1 else "airframes"
    return pytest.mark.skipif(
        missing,
        reason=(
            f"needs docker and a PX4 tree on this machine, the pinned checkout or commit, carrying the {names} {noun}"
        ),
    )


# A mark, not a skip at import, so a run that deselects `px4_sitl` lists none of these tests.
NEEDS_PX4_TREE = needs_px4_tree()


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
