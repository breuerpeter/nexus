"""Unit tests for ``scripts/ci/nightly_deps.py``."""

from __future__ import annotations

import importlib.util
import os
import stat
import subprocess
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("nightly_deps", _REPO / "scripts" / "ci" / "nightly_deps.py")
assert _SPEC and _SPEC.loader
nightly_deps = importlib.util.module_from_spec(_SPEC)
sys.modules["nightly_deps"] = nightly_deps
_SPEC.loader.exec_module(nightly_deps)


def test_parse_exported_closure_filters_platform_markers() -> None:
    exported = "\n".join(
        [
            "# header comment",
            "numpy==2.4.6 ; (platform_machine == 'arm64' and sys_platform == 'darwin') or (platform_machine == 'x86_64' and sys_platform == 'linux')",
            "nvidia-cudnn-cu13==9.10.2.21 ; platform_machine == 'x86_64' and sys_platform == 'linux'",
            "pywin32==308 ; sys_platform == 'win32'",
            "pyyaml==6.0.3",
            "cffi==2.0.0 ; python_full_version == '3.12.*'",
            "attrs==26.1.0 ; python_full_version ~= '3.12.0'",
            "oldpkg==1.0.0 ; python_full_version ~= '3.11.0'",
            "urlpkg @ https://example.org/pkg-1.0-py3-none-any.whl?sig=YQ== ; sys_platform == 'linux'",
        ]
    )
    linux = nightly_deps.parse_exported_closure(
        exported, {"platform_machine": "x86_64", "sys_platform": "linux", "python_full_version": "3.12.8"}
    )
    assert linux == {
        "attrs": "26.1.0",
        "cffi": "2.0.0",
        "numpy": "2.4.6",
        "nvidia-cudnn-cu13": "9.10.2.21",
        "pyyaml": "6.0.3",
    }

    macos = nightly_deps.parse_exported_closure(
        exported, {"platform_machine": "arm64", "sys_platform": "darwin", "python_full_version": "3.11.9"}
    )
    assert macos == {"numpy": "2.4.6", "oldpkg": "1.0.0", "pyyaml": "6.0.3"}


def test_diff_distributions_reports_removed_added_and_changed() -> None:
    locked = {"numpy": "2.4.6", "nvidia-cudnn-cu13": "9.10.2.21", "torch": "2.10.0"}
    installed = {"numpy": "2.0.0", "torch": "2.2.0", "nvidia-cudnn-cu12": "8.9.2.26", "nexus-uav": "0.1.0"}
    diffs = nightly_deps.diff_distributions(locked, installed)
    assert diffs == [
        ("numpy", "2.4.6", "2.0.0"),
        ("nvidia-cudnn-cu12", "<absent>", "8.9.2.26"),
        ("nvidia-cudnn-cu13", "9.10.2.21", "<removed>"),
        ("torch", "2.10.0", "2.2.0"),
    ]
    md = nightly_deps.format_diff_report("cpu-suite (lowest-direct)", diffs)
    assert "`nvidia-cudnn-cu13` | `9.10.2.21` | `<removed>`" in md


def test_build_dev_pins_keeps_consumer_floor_and_locks_dev_tools(tmp_path: Path) -> None:
    dev_reqs, merged = nightly_deps.build_dev_pins(
        _REPO / "pyproject.toml",
        exported_dev_text="pytest==9.1.1\npluggy==1.6.0\nnumpy==2.4.6\n",
        consumer_constraints_text="numpy==2.0.0\n",
    )
    assert any(r.startswith("pytest") for r in dev_reqs)
    assert not any(r.lower().startswith("nexus-uav") for r in dev_reqs)
    assert "numpy==2.0.0" in merged
    assert "numpy==2.4.6" not in merged
    assert "pytest==9.1.1" in merged
    assert "pluggy==1.6.0" in merged


def test_adr0001_report_separates_operational_error_from_incompatibility() -> None:
    root_lock = {"newton": "1.9.0", "warp-lang": "1.20.1", "mujoco-warp": "4.1.0"}
    rl_lock = {
        "isaaclab": "3.1.0",
        "newton-usd-schemas": "0.6.0",
        "usd-exchange": "2.4.0",
        "rerun-sdk": "0.41.0",
        "ulog-rrd": "0.2.1",
    }

    err_md, err_rc = nightly_deps.build_adr0001_report(
        rl_diff_text="",
        root_lock=root_lock,
        rl_lock=rl_lock,
        latest_isaaclab="3.1.0",
        cand_exit=2,
        cand_out_text="",
        cand_err_text="error: Failed to fetch: `https://pypi.org/simple/ulog-rrd/`: timed out",
    )
    assert err_rc == 2
    assert "operational/network error" in err_md
    assert "| incompatible |" not in err_md
    assert "unknown (compile error)" in err_md

    unsat_md, unsat_rc = nightly_deps.build_adr0001_report(
        rl_diff_text="Update rerun-sdk v0.41.0 -> v0.42.0\n",
        root_lock=root_lock,
        rl_lock=rl_lock,
        latest_isaaclab="3.2.0",
        cand_exit=1,
        cand_out_text="",
        cand_err_text="× No solution found when resolving dependencies:\nBecause isaaclab==3.2.0 depends on omegaconf>=3.0...",
    )
    assert unsat_rc == 1
    assert "FAILED (incompatible)" in unsat_md
    assert "| `isaaclab` | `3.1.0` | `<unsolved>` | incompatible |" in unsat_md

    ok_md, ok_rc = nightly_deps.build_adr0001_report(
        rl_diff_text="",
        root_lock=root_lock,
        rl_lock=rl_lock,
        latest_isaaclab="3.2.0",
        cand_exit=0,
        cand_out_text="isaaclab==3.2.0\nnewton==1.10.0\nwarp-lang==1.20.1\nmujoco-warp==4.1.0\nnewton-usd-schemas==0.9.0\nusd-exchange==2.4.0\nrerun-sdk==0.41.0\nulog-rrd==0.2.1\n",
        cand_err_text="",
    )
    assert ok_rc == 0
    assert "| `isaaclab` | `3.1.0` | `3.2.0` | upgrade available |" in ok_md
    assert "| `warp-lang` | `1.20.1` | `1.20.1` | current |" in ok_md


def test_workflow_shell_handoff_preserves_compile_exit_codes(tmp_path: Path) -> None:
    wf = yaml.safe_load((_REPO / ".github/workflows/nightly-deps.yml").read_text(encoding="utf-8"))
    script = wf["jobs"]["nexus-rl-highest"]["steps"][-1]["run"]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "lock" ]; then echo "Update rerun-sdk v0.41.0 -> v0.42.0"; exit "${FAKE_RL_EXIT:-0}"; fi\n'
        'if [[ "$*" == *"--no-deps"* ]]; then\n'
        '  out=""; for a in "$@"; do [ "$p" = "--output-file" ] && out="$a"; p="$a"; done\n'
        '  echo "isaaclab==3.2.0" > "$out"; exit 0\n'
        "fi\n"
        'if [ "${FAKE_UV_EXIT}" = "0" ]; then\n'
        '  out=""; for a in "$@"; do [ "$p" = "--output-file" ] && out="$a"; p="$a"; done\n'
        '  echo "isaaclab==3.2.0" > "$out"; exit 0\n'
        "fi\n"
        'echo "$FAKE_UV_ERR" >&2; exit "$FAKE_UV_EXIT"\n',
        encoding="utf-8",
    )
    fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IXUSR)
    fake_git = bin_dir / "git"
    fake_git.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_git.chmod(fake_git.stat().st_mode | stat.S_IXUSR)
    for tag, rl_code, code, err_msg, expect_rc, needles in (
        ("unsat", "0", "1", "× No solution found when resolving dependencies", 1, ("FAILED (incompatible)",)),
        ("net", "0", "2", "error: Failed to fetch: timed out", 2, ("operational/network error",)),
        (
            "rlfail",
            "1",
            "0",
            "",
            1,
            ("FAILED (exit 1; independent candidate solve still ran)", "upgrade available"),
        ),
    ):
        run_tmp = tmp_path / f"run-{tag}"
        run_tmp.mkdir()
        summary = run_tmp / "summary.md"
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "RUNNER_TEMP": str(run_tmp),
            "GITHUB_STEP_SUMMARY": str(summary),
            "FAKE_RL_EXIT": rl_code,
            "FAKE_UV_EXIT": code,
            "FAKE_UV_ERR": err_msg,
        }
        res = subprocess.run(["bash", "-c", script], check=False, cwd=_REPO, env=env, capture_output=True, text=True)
        assert res.returncode == expect_rc, res.stdout + res.stderr
        for needle in needles:
            assert needle in res.stdout
            assert needle in summary.read_text(encoding="utf-8")
