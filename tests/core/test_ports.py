"""The run's port map: each link that leaves the run, by name, to the address its client opens.

A lookup of a link the map holds returns its entry. A lookup of one it lacks fails at once,
with the reason the builder gave for keeping it out when it gave one, else with the links the map
holds, so a script learns why before it opens a client on nothing.
"""

import pytest

from nexus_uav._src.core.ports import PortMap, effective_bind_host, hosts_overlap, port_endpoint
from nexus_uav._src.peers.serial_bridge.fake import SerialBridgeFake


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"protocol": "tcp", "port": 5900}, "127.0.0.1"),
        ({"protocol": "tcp", "host": "0.0.0.0", "port": 5900}, "0.0.0.0"),
        ({"protocol": "udp", "port": 14540, "direction": "push"}, "127.0.0.1"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "127.0.0.2"}, "127.0.0.2"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "192.168.1.50"}, "0.0.0.0"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "::1"}, "::1"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "2001:db8::1"}, "::"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "localhost"}, "127.0.0.1"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "drone.local"}, "0.0.0.0"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "::"}, "::"),
        (
            {"protocol": "udp", "host": "127.0.0.3", "port": 14540, "direction": "push", "peer_host": "127.0.0.2"},
            "127.0.0.3",
        ),
    ],
)
def test_effective_bind_host_matches_proxy_derivation(entry, expected):
    """``effective_bind_host`` and ``port_endpoint`` derive the exact bind address used by port proxies."""
    assert effective_bind_host(entry) == expected
    assert port_endpoint(entry) == (entry["protocol"], entry["port"], expected)


@pytest.mark.parametrize(
    ("host_a", "host_b", "expected"),
    [
        ("", "127.0.0.2", False),
        (None, "127.0.0.2", False),
        ("127.0.0.1", "127.0.0.2", False),
        ("localhost", "127.0.0.2", False),
        ("0.0.0.0", "::1", False),
        ("0.0.0.0", "::", False),
        ("*", "::1", False),
        ("::", "", False),
        ("::", "127.0.0.1", False),
        ("0.0.0.0", "", True),
        ("0.0.0.0", None, True),
        ("0.0.0.0", "127.0.0.1", True),
        ("0.0.0.0", "127.0.0.2", True),
        ("*", "127.0.0.1", True),
        ("*", "", True),
        ("::", "::1", True),
        ("::1", "0:0:0:0:0:0:0:1", True),
        ("", "127.0.0.1", True),
        ("localhost", "", True),
    ],
)
def test_hosts_overlap_matches_socket_bind_families(host_a, host_b, expected):
    """``hosts_overlap`` resolves omitted hosts to IPv4 loopback and keeps IPv4 and IPv6 families disjoint."""
    assert hosts_overlap(host_a, host_b) is expected
    assert hosts_overlap(host_b, host_a) is expected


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

    # Disjoint bind hosts on the same protocol and port don't conflict.
    disjoint_hosts = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[
            _Peer("peer_a", {"link_a": {"protocol": "tcp", "port": 5900}}),
            _Peer("peer_b", {"link_b": {"protocol": "tcp", "host": "127.0.0.2", "port": 5900}}),
            _Peer("peer_c", {"link_c": {"protocol": "tcp", "host": "::1", "port": 5900}}),
        ],
    )
    assert set(disjoint_hosts.ports) == {"offboard", "link_a", "link_b", "link_c"}

    # Post-merge validation allows another peer to reuse User Datagram Protocol (UDP) 14540 when a peer suppresses offboard in either order.
    custom_udp = _Peer("custom_udp", {"telemetry": {"protocol": "udp", "host": "0.0.0.0", "port": 14540}})
    suppressor = _Peer("fake_px4", PortMap(missing={"offboard": "fake answers no offboard"}))
    for ordered_peers in ([suppressor, custom_udp], [custom_udp, suppressor]):
        runner = SessionRunner(
            clock=_Clock(),
            physics=_Physics(),
            sensors=[],
            controllers=[_Ctrl()],
            peers=ordered_peers,
        )
        assert "offboard" not in runner.ports
        assert runner.ports["telemetry"]["port"] == 14540

    # Internal reserved_ports() on a component still blocks a peer reusing that listener endpoint.
    class _ReservedCtrl(_Ctrl):
        def reserved_ports(self):
            return {"hil": {"protocol": "tcp", "host": "0.0.0.0", "port": 4560}}

    reserved_conflict = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_ReservedCtrl()],
        peers=[_Peer("bridge", {"controller": {"protocol": "tcp", "host": "0.0.0.0", "port": 4560}})],
    )
    with pytest.raises(ValueError, match=r"port 'controller' \(tcp 4560\) on bridge conflicts with 'hil'"):
        _ = reserved_conflict.ports

    # UDP push entries deriving bind host from peer_host conflict with listeners bound to that same address.
    push_peer = _Peer(
        "push_peer", {"stream": {"protocol": "udp", "port": 14555, "direction": "push", "peer_host": "127.0.0.2"}}
    )
    same_loopback = _Peer("udp_b", {"other": {"protocol": "udp", "host": "127.0.0.2", "port": 14555}})
    diff_loopback = _Peer("udp_c", {"other": {"protocol": "udp", "host": "127.0.0.1", "port": 14555}})
    push_conflict = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[push_peer, same_loopback],
    )
    with pytest.raises(ValueError, match=r"port 'other' \(udp 14555\) on udp_b conflicts with 'stream' on push_peer"):
        _ = push_conflict.ports
    push_ok = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[push_peer, diff_loopback],
    )
    assert set(push_ok.ports) == {"offboard", "stream", "other"}

    # Same-group peer reservations reject duplicate keys and overlapping ports in both peer registration orders.
    fake_bridge = SerialBridgeFake(port=5890, port_name="controller", serial={"radio": "/dev/null"})
    dup_key_dynamic = _Peer("dynamic_peer", {"controller": {"protocol": "tcp", "host": "0.0.0.0", "port": 5999}})
    for ordered_peers in ([dup_key_dynamic, fake_bridge], [fake_bridge, dup_key_dynamic]):
        runner = SessionRunner(
            clock=_Clock(),
            physics=_Physics(),
            sensors=[],
            controllers=[_Ctrl()],
            peers=ordered_peers,
        )
        with pytest.raises(ValueError, match=r"duplicate port name 'controller'"):
            _ = runner.ports

    overlap_dynamic = _Peer("dynamic_peer", {"alt_bridge": {"protocol": "tcp", "host": "0.0.0.0", "port": 5890}})
    for ordered_peers in ([overlap_dynamic, fake_bridge], [fake_bridge, overlap_dynamic]):
        runner = SessionRunner(
            clock=_Clock(),
            physics=_Physics(),
            sensors=[],
            controllers=[_Ctrl()],
            peers=ordered_peers,
        )
        with pytest.raises(ValueError, match=r"tcp 5890.*conflicts"):
            _ = runner.ports
