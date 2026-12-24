"""The run's port map: each link that leaves the run, by name, to the address its client opens.

A lookup of a link the map holds returns its entry. A lookup of one it lacks fails at once,
with the reason the builder gave for keeping it out when it gave one, else with the links the map
holds, so a script learns why before it opens a client on nothing.
"""

import pytest

from nexus_uav._src.core.ports import PortMap


def test_a_link_the_builder_left_out_fails_with_its_reason():
    """A lookup of a link the builder left out with a reason fails with that reason."""
    ports = PortMap(
        {"viewer": {"protocol": "grpc", "port": 9876}}, missing={"offboard": "the fake answers no offboard link"}
    )

    with pytest.raises(LookupError, match="the fake answers no offboard link"):
        ports["offboard"]


def test_a_link_the_map_never_heard_of_fails_naming_the_links_it_holds():
    """A lookup of a link the map holds no entry and no reason for fails naming the links it holds."""
    ports = PortMap({"viewer": {"protocol": "grpc", "port": 9876}})

    with pytest.raises(LookupError, match=r"no 'offboard' link.*'viewer'"):
        ports["offboard"]


def test_a_link_the_map_holds_reads_as_its_entry():
    """A lookup of a link the map holds returns its entry, and the map reads as a mapping of the links it holds."""
    ports = PortMap({"offboard": {"protocol": "udp", "port": 14540, "system_id": 1}}, missing={"viewer": "no viewer"})

    assert (ports["offboard"], dict(ports), "offboard" in ports, "viewer" in ports) == (
        {"protocol": "udp", "port": 14540, "system_id": 1},
        {"offboard": {"protocol": "udp", "port": 14540, "system_id": 1}},
        True,
        False,
    )


def test_session_runner_rejects_duplicate_live_ports_while_allowing_missing_suppression():
    """Two active port publishers sharing one key fail, while a peer's ``missing`` entry still suppresses a component port."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.loop import SessionRunner
    from nexus_uav._src.core.schema import SimTime

    class _Clock:
        dt = 0.004

        def now(self):
            return SimTime()

        def advance(self):
            return SimTime()

        def throttle(self):
            pass

    class _Physics:
        def reset(self):
            return {}

        def stages(self):
            return [Stage("clear", "device", lambda t: None), Stage("step", "device", lambda t: None)]

    class _Ctrl(Component):
        def ports(self):
            return {"offboard": {"protocol": "udp", "port": 14540}}

        def stages(self):
            return [Stage("exchange", "host", lambda t: True)]

    class _Peer:
        def __init__(self, name: str, result):
            self.name, self._result = name, result

        def ports(self):
            return self._result

        def start(self):
            pass

        def stop(self):
            pass

        def alive(self):
            return True

    suppressed = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[_Peer("fake_px4", PortMap(missing={"offboard": "fake answers no offboard"}))],
    )
    assert "offboard" not in suppressed.ports

    conflicting = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[
            _Peer("peer_a", {"link": {"protocol": "tcp", "port": 5900}}),
            _Peer("peer_b", {"link": {"protocol": "tcp", "port": 5901}}),
        ],
    )
    with pytest.raises(ValueError, match=r"duplicate port name 'link'.*peer_a.*peer_b"):
        _ = conflicting.ports

    overlapping_addr = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[
            _Peer("peer_a", {"link_a": {"protocol": "tcp", "host": "0.0.0.0", "port": 5900}}),
            _Peer("peer_b", {"link_b": {"protocol": "tcp", "host": "127.0.0.1", "port": 5900}}),
        ],
    )
    with pytest.raises(ValueError, match=r"port 'link_b' \(tcp 5900\) on peer_b conflicts with 'link_a' on peer_a"):
        _ = overlapping_addr.ports

    # Different protocols on the same port number don't conflict.
    different_proto = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[
            _Peer("peer_a", {"link_tcp": {"protocol": "tcp", "host": "0.0.0.0", "port": 5900}}),
            _Peer("peer_b", {"link_udp": {"protocol": "udp", "host": "0.0.0.0", "port": 5900}}),
        ],
    )
    assert set(different_proto.ports) == {"offboard", "link_tcp", "link_udp"}
