"""The run's port map: each link that leaves the run, by name, to the address its client opens.

A lookup of a link the map holds returns its entry. A lookup of one it lacks fails at once,
with the reason the builder gave for keeping it out when it gave one, else with the links the map
holds, so a script learns why before it opens a client on nothing.
"""

import pytest

from nexus_uav._src.core.ports import PortMap, effective_bind_host, hosts_overlap, normalize_bind_host, port_endpoint
from nexus_uav._src.peers.serial_bridge.fake import SerialBridgeFake


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"protocol": "tcp", "port": 5900}, "127.0.0.1"),
        ({"protocol": "tcp", "host": "0.0.0.0", "port": 5900}, "0.0.0.0"),
        ({"protocol": "tcp", "host": "localhost", "port": 5890}, "127.0.0.1"),
        ({"protocol": "tcp", "host": "LOCALHOST", "port": 5890}, "127.0.0.1"),
        ({"protocol": "tcp", "host": "*", "port": 5890}, "0.0.0.0"),
        ({"protocol": "udp", "port": 14540, "direction": "push"}, "127.0.0.1"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "127.0.0.2"}, "127.0.0.2"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "192.168.1.50"}, "0.0.0.0"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "::1"}, "::1"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "2001:db8::1"}, "::"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "localhost"}, "127.0.0.1"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "*"}, "0.0.0.0"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "drone.local"}, "0.0.0.0"),
        ({"protocol": "udp", "port": 14540, "direction": "push", "peer_host": "::"}, "::"),
        (
            {"protocol": "udp", "host": "127.0.0.3", "port": 14540, "direction": "push", "peer_host": "127.0.0.2"},
            "127.0.0.3",
        ),
    ],
)
def test_effective_bind_host_matches_proxy_derivation(entry, expected):
    """``effective_bind_host``, ``normalize_bind_host``, and ``port_endpoint`` derive the exact proxy bind address."""
    assert effective_bind_host(entry) == expected
    assert port_endpoint(entry) == (entry["protocol"], entry["port"], expected)
    assert normalize_bind_host("localhost") == "127.0.0.1"
    assert normalize_bind_host("*") == "0.0.0.0"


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

    # A later peer's missing entry never erases a sibling peer's live entry before endpoint overlap checks.
    conflict_masked = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[
            _Peer("peer_a", {"link_a": {"protocol": "tcp", "host": "0.0.0.0", "port": 5900}}),
            _Peer("peer_b", {"link_b": {"protocol": "tcp", "host": "0.0.0.0", "port": 5900}}),
            _Peer("fake_suppressor", PortMap(missing={"link_a": "suppressed by fake"})),
        ],
    )
    with pytest.raises(ValueError, match=r"port 'link_b' \(tcp 5900\) on peer_b conflicts with 'link_a' on peer_a"):
        _ = conflict_masked.ports

    # A sibling peer's missing entry also leaves a non-conflicting peer's live entry intact in either order.
    live_peer = _Peer("peer_a", {"link_a": {"protocol": "tcp", "host": "0.0.0.0", "port": 5905}})
    sibling_missing = _Peer("fake_suppressor", PortMap(missing={"link_a": "suppressed by fake"}))
    for ordered_peers in ([live_peer, sibling_missing], [sibling_missing, live_peer]):
        runner = SessionRunner(
            clock=_Clock(),
            physics=_Physics(),
            sensors=[],
            controllers=[_Ctrl()],
            peers=ordered_peers,
        )
        assert runner.ports["link_a"]["port"] == 5905


def test_setup_port_proxies_canonicalizes_localhost_and_star_hosts(monkeypatch):
    """``_setup_port_proxies`` canonicalizes ``localhost`` to ``127.0.0.1`` and ``*`` to ``0.0.0.0``."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.loop import SessionRunner
    from nexus_uav._src.core.relay import LinkFaultRelay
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
        def stages(self):
            return [Stage("exchange", "host", lambda t: True)]

    class _Peer:
        def __init__(self, name: str, ports: dict):
            self.name, self._ports = name, ports

        def ports(self):
            return self._ports

        def start(self):
            pass

        def stop(self):
            pass

        def alive(self):
            return True

    recorded: list[tuple[str, tuple[str, int], tuple[str, int]]] = []

    class _FakeProxy:
        def __init__(self, port: int) -> None:
            self.local_addr = ("127.0.0.1", port)

        def stop(self) -> None:
            pass

    def _fake_tcp_proxy(remote, *, bind=("127.0.0.1", 0), name=""):
        recorded.append((name, remote, bind))
        return _FakeProxy(41000 + len(recorded))

    monkeypatch.setattr(LinkFaultRelay, "tcp_proxy", staticmethod(_fake_tcp_proxy))
    runner = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[
            _Peer("p_local", {"local_link": {"protocol": "tcp", "host": "localhost", "port": 5910}}),
            _Peer("p_star", {"wild_link": {"protocol": "tcp", "host": "*", "port": 5911}}),
        ],
    )
    try:
        runner._setup_port_proxies()
    finally:
        runner._teardown()
    assert recorded == [
        ("port-proxy-local_link", ("127.0.0.1", 5910), ("127.0.0.1", 0)),
        ("port-proxy-wild_link", ("127.0.0.1", 5911), ("0.0.0.0", 0)),
    ]


def test_setup_port_proxies_wraps_mixed_family_udp_push_peer_host_as_run_error():
    """Mixed IPv4/IPv6 ``peer_host`` on a UDP push link raises ``RunError`` naming the link on setup and update."""
    import socket

    from nexus_uav._src.core.errors import RunError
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
        def stages(self):
            return [Stage("exchange", "host", lambda t: True)]

    class _MutablePeer:
        def __init__(self, name: str, entry: dict):
            self.name, self.entry = name, entry

        def ports(self):
            return {self.name: self.entry}

        def start(self):
            pass

        def stop(self):
            pass

        def alive(self):
            return True

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("0.0.0.0", 0))
        udp_port = int(probe.getsockname()[1])

    # Setup fails with RunError naming the link on mixed IPv4 host + IPv6 peer_host.
    setup_runner = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[
            _MutablePeer(
                "mixed_push",
                {"protocol": "udp", "host": "0.0.0.0", "port": udp_port, "direction": "push", "peer_host": "::1"},
            )
        ],
    )
    try:
        with pytest.raises(RunError, match=r"cannot proxy link 'mixed_push'"):
            setup_runner._setup_port_proxies()
    finally:
        setup_runner._teardown()

    # Live peer_host reconciliation also wraps a mixed-family update into RunError naming the link.
    dyn_peer = _MutablePeer("dyn_push", {"protocol": "udp", "host": "0.0.0.0", "port": udp_port, "direction": "push"})
    update_runner = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Ctrl()],
        peers=[dyn_peer],
    )
    try:
        update_runner._setup_port_proxies()
        dyn_peer.entry = {
            "protocol": "udp",
            "host": "0.0.0.0",
            "port": udp_port,
            "direction": "push",
            "peer_host": "::1",
        }
        with pytest.raises(RunError, match=r"cannot restrict link 'dyn_push'"):
            update_runner._setup_port_proxies()
    finally:
        update_runner._teardown()


def test_gimbal_and_xrce_agent_reserved_ports_block_conflicting_peers(tmp_path):
    """Internal User Datagram Protocol (UDP) reservations on ``GimbalController`` and ``XrceAgent`` reject overlapping peers pre-start."""
    from nexus_uav._src.build.launch import _check_peer_ports
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.xrce_agent import AGENT_PORT
    from nexus_uav._src.peers.xrce_agent.runner import XrceAgent
    from nexus_uav._src.vehicle.controllers.gimbal import GimbalController
    from nexus_uav._src.vehicle.controllers.gimbal_device import PORT as GIMBAL_PORT

    class _StaticUdpPeer:
        static_ports = True

        def __init__(self, key: str, host: str, port: int) -> None:
            self._key, self._host, self._port = key, host, port

        def ports(self) -> dict[str, dict[str, object]]:
            return {self._key: {"protocol": "udp", "host": self._host, "port": self._port}}

    # GimbalController binds its base port plus instance on 0.0.0.0.
    gimbal = object.__new__(GimbalController)
    gimbal._port = GIMBAL_PORT + 2
    assert gimbal.reserved_ports() == {"gimbal": {"protocol": "udp", "host": "0.0.0.0", "port": GIMBAL_PORT + 2}}
    with pytest.raises(ValueError, match=rf"udp {GIMBAL_PORT + 2}.*conflicts.*'gimbal'"):
        _check_peer_ports(
            [("/vehicle/Peer", _StaticUdpPeer("other", "127.0.0.1", GIMBAL_PORT + 2))],
            components=[("/vehicle/Gimbal", gimbal)],
        )

    # XrceAgent reserves UDP AGENT_PORT + instance on 0.0.0.0 (udp4) or :: (udp6).
    pin = PeerPin(ref="eProsima/Micro-XRCE-DDS-Agent@abcdef1", source="test")
    agent_v4 = XrceAgent(transport="udp4", pin=pin, instance=1, log_dir=tmp_path / "xrce4")
    assert agent_v4.reserved_ports() == {"xrce": {"protocol": "udp", "host": "0.0.0.0", "port": AGENT_PORT + 1}}
    with pytest.raises(ValueError, match=rf"udp {AGENT_PORT + 1}.*conflicts.*'xrce'"):
        _check_peer_ports(
            [
                ("/vehicle/XrceAgent", agent_v4),
                ("/vehicle/Peer", _StaticUdpPeer("other", "127.0.0.1", AGENT_PORT + 1)),
            ]
        )

    agent_v6 = XrceAgent(transport="udp6", pin=pin, instance=1, log_dir=tmp_path / "xrce6")
    assert agent_v6.reserved_ports() == {"xrce": {"protocol": "udp", "host": "::", "port": AGENT_PORT + 1}}
    # Disjoint IPv4 listener coexists with udp6 agent, while IPv6 listener conflicts.
    _check_peer_ports(
        [
            ("/vehicle/XrceAgent", agent_v6),
            ("/vehicle/PeerV4", _StaticUdpPeer("other_v4", "127.0.0.1", AGENT_PORT + 1)),
        ]
    )
    with pytest.raises(ValueError, match=rf"udp {AGENT_PORT + 1}.*conflicts.*'xrce'"):
        _check_peer_ports(
            [
                ("/vehicle/XrceAgent", agent_v6),
                ("/vehicle/PeerV6", _StaticUdpPeer("other_v6", "::1", AGENT_PORT + 1)),
            ]
        )
