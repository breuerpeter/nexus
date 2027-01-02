"""How the PX4 peer reaches its PX4 tree: the fetch of the pinned commit into a folder it owns, with
the interim airframe patch. ``tests/peers/test_pins.py`` covers where the pin comes from.

A git repository in the test's folder stands in for PX4-Autopilot, so a fetch touches no network.
"""

import subprocess
from pathlib import Path

import pytest

from nexus_uav._src.peers.px4_sitl import checkout

AIRFRAME = Path("ROMFS/px4fmu_common/init.d-posix/airframes/80000_none_astro_max")
MAG_PATCH = "param set-default EKF2_MAG_TYPE 6"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _repository(tmp_path) -> tuple[str, str]:
    """A stand-in PX4-Autopilot: one commit carrying the airframe without the patch. Returns its URL
    and that commit's sha.
    """
    repo = tmp_path / "px4-autopilot"
    (repo / AIRFRAME).parent.mkdir(parents=True)
    (repo / AIRFRAME).write_text("#!/bin/sh\n. ${R}etc/init.d/rc.mc_defaults\n")
    (repo / "Makefile").write_text("px4_sitl:\n\ttrue\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "the pinned tree")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")  # a fetch by sha, as from GitHub
    return str(repo), _git(repo, "rev-parse", "HEAD")


def test_the_fetched_tree_is_the_pinned_commit_and_carries_the_interim_airframe_patch_once(tmp_path):
    """The fetched tree is the pinned commit and carries the interim airframe patch once.

    Given a fetch into an empty folder against a stand-in repository, when reading the airframe file,
    then the checkout is at the pin and ``param set-default EKF2_MAG_TYPE 6`` occurs once, and once
    again after a second fetch.
    """
    url, sha = _repository(tmp_path)
    dest = tmp_path / "checkout"

    checkout.fetch(dest, url=url, sha=sha)
    first = (dest / AIRFRAME).read_text().count(MAG_PATCH)
    checkout.fetch(dest, url=url, sha=sha)
    second = (dest / AIRFRAME).read_text().count(MAG_PATCH)

    assert (_git(dest, "rev-parse", "HEAD"), first, second) == (sha, 1, 1)


def test_checkout_fetch_rejects_symlinked_airframe_escaping_checkout(tmp_path):
    """``checkout.fetch`` refuses to append to a symlinked airframe or directory pointing outside the checkout."""
    host_target = tmp_path / "outside_host_file.sh"
    host_target.write_text("#!/bin/sh\n# untouched\n")

    # 1) Direct symlink at the airframe path pointing outside the checkout.
    dest_file_link = tmp_path / "checkout_file_link"
    (dest_file_link / AIRFRAME).parent.mkdir(parents=True)
    (dest_file_link / "Makefile").write_text("px4_sitl:\n\ttrue\n")
    (dest_file_link / AIRFRAME).symlink_to(host_target)

    with pytest.raises(RuntimeError, match="unsafe PX4 airframe path"):
        checkout.fetch(dest_file_link, url="https://example.invalid/px4.git", sha="0" * 40)
    assert host_target.read_text() == "#!/bin/sh\n# untouched\n"

    # 2) Symlinked parent directory along the airframe path pointing outside the checkout.
    outside_dir = tmp_path / "outside_airframes"
    outside_dir.mkdir()
    outside_airframe = outside_dir / AIRFRAME.name
    outside_airframe.write_text("#!/bin/sh\n# outside dir\n")

    dest_dir_link = tmp_path / "checkout_dir_link"
    (dest_dir_link / AIRFRAME).parent.parent.mkdir(parents=True)
    (dest_dir_link / "Makefile").write_text("px4_sitl:\n\ttrue\n")
    (dest_dir_link / AIRFRAME).parent.symlink_to(outside_dir)

    with pytest.raises(RuntimeError, match="unsafe PX4 airframe path"):
        checkout.fetch(dest_dir_link, url="https://example.invalid/px4.git", sha="0" * 40)
    assert outside_airframe.read_text() == "#!/bin/sh\n# outside dir\n"
