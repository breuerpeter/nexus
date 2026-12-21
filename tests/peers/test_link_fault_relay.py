"""Unit and integration tests for :class:`TcpFaultProxy` and :meth:`LinkFaultRelay.udp_push` (#466)."""

from __future__ import annotations

import math
import socket
import threading
import time

import pytest

from nexus_uav._src.peers.relay import LinkFaultRelay, TcpFaultProxy


class _TcpEchoServer:
    """Minimal multi-client Transmission Control Protocol (TCP) echo server for proxy tests."""

    def __init__(self, host: str = "127.0.0.1") -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, 0))
        self._sock.listen(16)
        self._sock.settimeout(0.05)
        self.addr: tuple[str, int] = self._sock.getsockname()[:2]
        self.accepted_count = 0
        self._stop = threading.Event()
        self._conns: list[socket.socket] = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._serve, name="test-tcp-echo", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with self._lock:
                self.accepted_count += 1
                self._conns.append(conn)
            threading.Thread(target=self._echo, args=(conn,), name="test-tcp-echo-conn", daemon=True).start()

    def _echo(self, conn: socket.socket) -> None:
        conn.settimeout(0.1)
        try:
            while not self._stop.is_set():
                try:
                    data = conn.recv(65536)
                except TimeoutError:
                    continue
                except OSError:
                    return
                if not data:
                    return
                conn.sendall(data)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self._sock.close()
        except OSError:
            pass
        with self._lock:
            conns, self._conns = self._conns, []
        for conn in conns:
            try:
                conn.close()
            except OSError:
                pass


def _recv_exact(sock: socket.socket, n: int, timeout: float = 2.0) -> bytes:
    sock.settimeout(timeout)
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while len(buf) < n and time.monotonic() < deadline:
        sock.settimeout(max(0.01, deadline - time.monotonic()))
        chunk = sock.recv(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def test_tcp_fault_proxy_multi_client_cut_restore_reject_delay_rate_and_teardown() -> None:
    """``LinkFaultRelay.tcp_proxy`` forwards many clients, cuts mid-stream, rejects new clients while cut,
    applies live delay and rate limits, and tears down cleanly.
    """
    server = _TcpEchoServer()
    try:
        # Passing wildcard upstream "0.0.0.0" maps cleanly to loopback 127.0.0.1.
        with LinkFaultRelay.tcp_proxy(("0.0.0.0", server.addr[1]), seed=17) as proxy:
            assert isinstance(proxy, TcpFaultProxy)
            assert proxy.is_stream is True
            assert proxy.is_cut is False
            assert proxy.delay_ms == 0.0
            assert proxy.drop_rate == 0.0
            assert proxy.rate_kbps is None
            assert proxy.alive() is True

            # Parameter validation rejects bad values without mutating proxy state.
            for bad_delay in (-1.0, math.nan, math.inf, True):
                with pytest.raises(ValueError, match="non-negative"):
                    proxy.set_delay_ms(bad_delay)
            for bad_rate in (0.0, -5.0, math.nan, math.inf, True):
                with pytest.raises(ValueError, match="rate_kbps"):
                    proxy.set_rate_kbps(bad_rate)
            for bad_drop in (-0.1, 1.1, math.nan, True):
                with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
                    proxy.set_drop_rate(bad_drop)

            # Two concurrent clients exchange independent traffic cleanly.
            c1 = socket.create_connection(proxy.local_addr, timeout=2.0)
            c2 = socket.create_connection(proxy.local_addr, timeout=2.0)
            try:
                c1.sendall(b"client-one")
                c2.sendall(b"client-two")
                assert _recv_exact(c1, 10) == b"client-one"
                assert _recv_exact(c2, 10) == b"client-two"

                # Live cut drops mid-stream traffic on existing connections and rejects new ones.
                accepted_before_cut = server.accepted_count
                proxy.cut()
                assert proxy.is_cut is True
                c1.sendall(b"lost-midstream")
                c1.settimeout(0.15)
                with pytest.raises(TimeoutError):
                    c1.recv(64)

                # New client connecting during cut closes cleanly without reaching upstream.
                c_rejected = socket.create_connection(proxy.local_addr, timeout=2.0)
                try:
                    c_rejected.settimeout(0.5)
                    try:
                        got = c_rejected.recv(64)
                        assert got == b""
                    except ConnectionResetError:
                        pass
                finally:
                    c_rejected.close()
                time.sleep(0.05)
                assert server.accepted_count == accepted_before_cut

                # Restore resumes existing connections and allows new ones.
                proxy.restore()
                assert proxy.is_cut is False
                c1.sendall(b"after-cut-1")
                c2.sendall(b"after-cut-2")
                assert _recv_exact(c1, 11) == b"after-cut-1"
                assert _recv_exact(c2, 11) == b"after-cut-2"

                # Live delay applies in both directions (round-trip >= 2 * delay_ms).
                proxy.set_delay_ms(60.0)
                assert proxy.delay_ms == pytest.approx(60.0)
                t0 = time.monotonic()
                c1.sendall(b"delayed")
                assert _recv_exact(c1, 7) == b"delayed"
                assert time.monotonic() - t0 >= 0.09
                proxy.set_delay_ms(0.0)

                # Live rate_kbps throttles throughput on active and newly accepted clients.
                proxy.set_rate_kbps(80.0)
                assert proxy.rate_kbps == pytest.approx(80.0)
                c3 = socket.create_connection(proxy.local_addr, timeout=2.0)
                try:
                    payload = b"R" * 2000  # 2000 B at 80 kbps (10000 B/s) >= 0.2 s one-way
                    t1 = time.monotonic()
                    c3.sendall(payload)
                    assert _recv_exact(c3, len(payload), timeout=3.0) == payload
                    assert time.monotonic() - t1 >= 0.16
                finally:
                    c3.close()
                proxy.set_rate_kbps(None)
                assert proxy.rate_kbps is None
            finally:
                c1.close()
                c2.close()

            bound_addr = proxy.local_addr
        assert proxy.alive() is False
        proxy.stop()  # idempotent
        # Teardown closes the listening socket.
        with pytest.raises(OSError):
            socket.create_connection(bound_addr, timeout=0.5).close()
    finally:
        server.close()


def test_link_fault_relay_udp_push_bidirectional_faults_and_spoof_rejection() -> None:
    """``LinkFaultRelay.udp_push`` relays peer-pushed User Datagram Protocol (UDP) traffic to a bound client,
    routes replies back to the peer, rejects spoofed client senders, and enforces cut, delay, loss, and rate limits.
    """
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    spoofer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        client.bind(("127.0.0.1", 0))
        peer.bind(("127.0.0.1", 0))
        spoofer.bind(("127.0.0.1", 0))
        client.settimeout(2.0)
        peer.settimeout(2.0)
        client_addr = client.getsockname()[:2]

        with LinkFaultRelay.udp_push(("127.0.0.1", 0), client_addr, seed=99) as relay:
            assert relay.is_stream is False
            assert relay.local_addr is not None
            assert relay.alive() is True

            # Peer pushes to relay's bound port; client receives from relay's Socket B and replies.
            peer.sendto(b"hb-1", relay.local_addr)
            data, socket_b_addr = client.recvfrom(4096)
            assert data == b"hb-1"

            # The proxy drops traffic from an unrelated sender to Socket B.
            spoofer.sendto(b"spoof", socket_b_addr)
            peer.settimeout(0.12)
            with pytest.raises(TimeoutError):
                peer.recvfrom(4096)
            peer.settimeout(2.0)

            # Client reply routes back to peer via Socket A.
            client.sendto(b"cmd-1", socket_b_addr)
            reply, src_addr = peer.recvfrom(4096)
            assert reply == b"cmd-1"
            assert src_addr[:2] == relay.local_addr

            # Cut drops traffic in both directions and drains cut-period backlog on restore.
            relay.cut()
            peer.sendto(b"cut-peer", relay.local_addr)
            client.sendto(b"cut-client", socket_b_addr)
            client.settimeout(0.12)
            peer.settimeout(0.12)
            with pytest.raises(TimeoutError):
                client.recvfrom(4096)
            with pytest.raises(TimeoutError):
                peer.recvfrom(4096)

            relay.restore()
            client.settimeout(2.0)
            peer.settimeout(2.0)
            peer.sendto(b"after-restore", relay.local_addr)
            assert client.recvfrom(4096)[0] == b"after-restore"

            # Delay adds wall-clock latency in both directions.
            relay.set_delay_ms(80.0)
            t0 = time.monotonic()
            peer.sendto(b"slow-pkt", relay.local_addr)
            assert client.recvfrom(4096)[0] == b"slow-pkt"
            assert time.monotonic() - t0 >= 0.06
            relay.set_delay_ms(0.0)

            # Deterministic seeded loss drops part of a burst cleanly.
            relay.set_drop_rate(0.5)
            for idx in range(20):
                peer.sendto(f"loss-{idx:02d}".encode(), relay.local_addr)
                time.sleep(0.005)
            time.sleep(0.05)
            client.settimeout(0.12)
            received: list[bytes] = []
            while True:
                try:
                    received.append(client.recvfrom(4096)[0])
                except TimeoutError:
                    break
            assert 0 < len(received) < 20
            relay.set_drop_rate(0.0)

            # Rate limiting paces UDP push bursts.
            relay.set_rate_kbps(64.0)  # 8000 B/s
            client.settimeout(2.0)
            t1 = time.monotonic()
            for _ in range(3):
                peer.sendto(b"u" * 800, relay.local_addr)
            for _ in range(3):
                assert len(client.recvfrom(2048)[0]) == 800
            assert time.monotonic() - t1 >= 0.18

        assert relay.alive() is False
        relay.stop()  # idempotent
    finally:
        client.close()
        peer.close()
        spoofer.close()


def test_udp_push_binds_wildcard_for_non_loopback_and_supports_ipv6() -> None:
    """``LinkFaultRelay.udp_push`` binds Socket B to loopback for loopback clients, to wildcard for
    non-loopback clients, and forwards IPv6 loopback datagrams using the full sockaddr tuple.
    """
    with LinkFaultRelay.udp_push(("127.0.0.1", 0), ("127.0.0.1", 55551)) as lo_relay:
        assert lo_relay._owned_sockets[1].getsockname()[0] == "127.0.0.1"

    with LinkFaultRelay.udp_push(("127.0.0.1", 0), ("192.0.2.1", 55552)) as ext_relay:
        assert ext_relay._owned_sockets[1].getsockname()[0] == "0.0.0.0"

    # Exercise IPv6 loopback bidirectional forwarding and non-loopback IPv6 wildcard bind when host supports IPv6.
    try:
        v6_client = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        v6_client.bind(("::1", 0))
    except OSError:
        return

    v6_peer = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    try:
        v6_peer.bind(("::1", 0))
        v6_client.settimeout(2.0)
        v6_peer.settimeout(2.0)
        client_addr = v6_client.getsockname()[:2]

        with LinkFaultRelay.udp_push(("::1", 0), client_addr) as v6_relay:
            assert v6_relay._owned_sockets[1].getsockname()[0] == "::1"
            assert v6_relay.local_addr is not None
            v6_peer.sendto(b"v6-hb", v6_relay.local_addr)
            got, sock_b_addr = v6_client.recvfrom(4096)
            assert got == b"v6-hb"
            v6_client.sendto(b"v6-ack", sock_b_addr)
            reply, src_addr = v6_peer.recvfrom(4096)
            assert reply == b"v6-ack"
            assert src_addr[:2] == v6_relay.local_addr

        with LinkFaultRelay.udp_push(("::1", 0), ("2001:db8::1", 55553)) as v6_ext:
            assert v6_ext._owned_sockets[1].getsockname()[0] == "::"
    finally:
        v6_client.close()
        v6_peer.close()


def test_tcp_fault_proxy_reaps_half_dead_write_only_server_child() -> None:
    """When a client disconnects from a write-only TCP server that never reads End of File (EOF), the child relay exits
    and ``TcpFaultProxy`` reaps its child entry and sockets promptly.
    """
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(8)
    server_sock.settimeout(0.05)
    stop_srv = threading.Event()
    srv_conns: list[socket.socket] = []

    def _write_only_conn(conn: socket.socket) -> None:
        try:
            while not stop_srv.is_set():
                conn.sendall(b"stream-chunk!")
                time.sleep(0.01)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _serve() -> None:
        while not stop_srv.is_set():
            try:
                conn, _ = server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            srv_conns.append(conn)
            threading.Thread(target=_write_only_conn, args=(conn,), daemon=True).start()

    srv_thread = threading.Thread(target=_serve, daemon=True)
    srv_thread.start()
    try:
        with LinkFaultRelay.tcp_proxy(server_sock.getsockname()[:2]) as proxy:
            cli1 = socket.create_connection(proxy.local_addr, timeout=2.0)
            try:
                assert _recv_exact(cli1, 13) == b"stream-chunk!"
                assert len(proxy._children) == 1
            finally:
                cli1.close()

            # Child relay must observe client end-of-file and write failure, then exit without leaking.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with proxy._lock:
                    remaining = len(proxy._children)
                if remaining == 0:
                    break
                time.sleep(0.02)
            with proxy._lock:
                assert len(proxy._children) == 0

            # Later clients continue to work cleanly.
            cli2 = socket.create_connection(proxy.local_addr, timeout=2.0)
            try:
                assert _recv_exact(cli2, 13) == b"stream-chunk!"
            finally:
                cli2.close()
    finally:
        stop_srv.set()
        srv_thread.join(timeout=2.0)
        server_sock.close()
        for conn in srv_conns:
            try:
                conn.close()
            except OSError:
                pass
