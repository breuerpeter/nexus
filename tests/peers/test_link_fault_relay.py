"""Unit and integration tests for :class:`TcpFaultProxy` and :meth:`LinkFaultRelay.udp_push` (#466)."""

from __future__ import annotations

import math
import socket
import threading
import time

import pytest

from nexus_uav._src.peers.relay import LinkFaultRelay, TcpFaultProxy, UdpServerFaultProxy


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


def test_udp_push_pins_first_peer_and_enforces_optional_peer_host_and_port() -> None:
    """``LinkFaultRelay.udp_push`` pins the first valid peer sender and honors optional ``peer_host`` and ``peer_port``."""
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    hijacker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    alt_peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        client.bind(("127.0.0.1", 0))
        peer.bind(("127.0.0.1", 0))
        hijacker.bind(("127.0.0.1", 0))
        alt_peer.bind(("127.0.0.2", 0))
        client.settimeout(2.0)
        peer.settimeout(2.0)
        hijacker.settimeout(0.15)
        alt_peer.settimeout(2.0)
        client_addr = client.getsockname()[:2]
        peer_port = int(peer.getsockname()[1])

        for bad_port in (0, 65536, -1, True):
            with pytest.raises(ValueError, match="peer_port"):
                LinkFaultRelay.udp_push(("127.0.0.1", 0), client_addr, peer_port=bad_port)

        # 1. Without peer_port: first valid sender pins peer_addr; later unrelated senders can't hijack replies.
        with LinkFaultRelay.udp_push(("127.0.0.1", 0), client_addr) as relay:
            assert relay.local_addr is not None
            peer.sendto(b"hb-legit", relay.local_addr)
            got, sock_b_addr = client.recvfrom(4096)
            assert got == b"hb-legit"

            # Relay drops an unrelated loopback sender on another port and doesn't overwrite peer_addr.
            hijacker.sendto(b"hb-hijack", relay.local_addr)
            client.settimeout(0.12)
            with pytest.raises(TimeoutError):
                client.recvfrom(4096)
            client.settimeout(2.0)

            client.sendto(b"cmd-to-legit", sock_b_addr)
            assert peer.recvfrom(4096)[0] == b"cmd-to-legit"
            with pytest.raises(TimeoutError):
                hijacker.recvfrom(4096)

        # 2. With explicit peer_port: the relay rejects unrelated senders even before the legitimate peer speaks.
        with LinkFaultRelay.udp_push(
            ("127.0.0.1", 0), client_addr, peer_host="127.0.0.1", peer_port=peer_port
        ) as pinned:
            assert pinned.local_addr is not None
            hijacker.sendto(b"early-spoof", pinned.local_addr)
            client.settimeout(0.12)
            with pytest.raises(TimeoutError):
                client.recvfrom(4096)
            client.settimeout(2.0)

            peer.sendto(b"exact-peer", pinned.local_addr)
            got, sock_b_addr = client.recvfrom(4096)
            assert got == b"exact-peer"
            client.sendto(b"exact-reply", sock_b_addr)
            assert peer.recvfrom(4096)[0] == b"exact-reply"

        # 3. With explicit peer_host on wildcard bind: the relay rejects other hosts until the expected host speaks.
        with LinkFaultRelay.udp_push(("0.0.0.0", 0), client_addr, peer_host="127.0.0.2") as host_filtered:
            assert host_filtered.local_addr is not None
            hijacker.sendto(b"wrong-host", ("127.0.0.1", host_filtered.local_addr[1]))
            client.settimeout(0.12)
            with pytest.raises(TimeoutError):
                client.recvfrom(4096)
            client.settimeout(2.0)

            alt_peer.sendto(b"right-host", ("127.0.0.2", host_filtered.local_addr[1]))
            got, sock_b_addr = client.recvfrom(4096)
            assert got == b"right-host"
            client.sendto(b"ack-right-host", sock_b_addr)
            assert alt_peer.recvfrom(4096)[0] == b"ack-right-host"
    finally:
        client.close()
        peer.close()
        hijacker.close()
        alt_peer.close()


def test_udp_server_fault_proxy_isolates_concurrent_clients_and_evicts_lru() -> None:
    """``UdpServerFaultProxy`` keeps per-client upstream UDP sockets so interleaved replies always reach their caller."""
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client_a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client_b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client_c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        server.bind(("127.0.0.1", 0))
        client_a.bind(("127.0.0.1", 0))
        client_b.bind(("127.0.0.1", 0))
        client_c.bind(("127.0.0.1", 0))
        for sock in (server, client_a, client_b, client_c):
            sock.settimeout(2.0)

        with LinkFaultRelay.udp_server(server.getsockname()[:2], max_clients=2, seed=11) as proxy:
            assert isinstance(proxy, UdpServerFaultProxy)
            assert proxy.is_stream is False
            assert proxy.alive() is True

            # Interleave A and B before the server answers either request.
            client_a.sendto(b"req-A", proxy.local_addr)
            req_a, up_a = server.recvfrom(4096)
            client_b.sendto(b"req-B", proxy.local_addr)
            req_b, up_b = server.recvfrom(4096)
            assert (req_a, req_b) == (b"req-A", b"req-B")
            assert up_a != up_b

            # Server replies to A first and B second; each client receives only its own reply.
            server.sendto(b"reply-A", up_a)
            server.sendto(b"reply-B", up_b)
            assert client_a.recvfrom(4096)[0] == b"reply-A"
            assert client_b.recvfrom(4096)[0] == b"reply-B"

            # Reverse reply order (B before A) also routes cleanly.
            client_a.sendto(b"req-A2", proxy.local_addr)
            assert server.recvfrom(4096) == (b"req-A2", up_a)
            client_b.sendto(b"req-B2", proxy.local_addr)
            assert server.recvfrom(4096) == (b"req-B2", up_b)
            server.sendto(b"reply-B2", up_b)
            server.sendto(b"reply-A2", up_a)
            assert client_b.recvfrom(4096)[0] == b"reply-B2"
            assert client_a.recvfrom(4096)[0] == b"reply-A2"

            # A third client evicts the least recently used client so the table stays bounded at max_clients.
            client_c.sendto(b"req-C", proxy.local_addr)
            req_c, up_c = server.recvfrom(4096)
            assert req_c == b"req-C"
            server.sendto(b"reply-C", up_c)
            assert client_c.recvfrom(4096)[0] == b"reply-C"
            with proxy._lock:
                assert len(proxy._clients) == 2

            # Cut blocks traffic and restore resumes cleanly.
            proxy.cut()
            assert proxy.is_cut is True
            client_c.sendto(b"dropped", proxy.local_addr)
            server.settimeout(0.12)
            with pytest.raises(TimeoutError):
                server.recvfrom(4096)
            server.settimeout(2.0)
            proxy.restore()
            assert proxy.is_cut is False
            client_c.sendto(b"after-restore", proxy.local_addr)
            assert server.recvfrom(4096)[0] == b"after-restore"

        assert proxy.alive() is False
    finally:
        server.close()
        client_a.close()
        client_b.close()
        client_c.close()


def test_tcp_fault_proxy_shares_directional_rate_budget_across_concurrent_connections() -> None:
    """Two simultaneous TCP connections through one ``TcpFaultProxy`` share a single directional rate cap."""
    payload_size = 3000
    rate_kbps = 80.0  # 10,000 bytes/s total -> 6,000 bytes across 2 clients takes >= 0.60 s
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(8)
    server_sock.settimeout(0.05)
    stop_srv = threading.Event()
    srv_conns: list[socket.socket] = []

    def _sink_conn(conn: socket.socket) -> None:
        conn.settimeout(3.0)
        try:
            got = 0
            while got < payload_size and not stop_srv.is_set():
                chunk = conn.recv(65536)
                if not chunk:
                    return
                got += len(chunk)
            if got == payload_size:
                conn.sendall(b"K")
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
            threading.Thread(target=_sink_conn, args=(conn,), daemon=True).start()

    srv_thread = threading.Thread(target=_serve, daemon=True)
    srv_thread.start()
    try:
        with LinkFaultRelay.tcp_proxy(server_sock.getsockname()[:2]) as proxy:
            proxy.set_rate_kbps(rate_kbps)
            c1 = socket.create_connection(proxy.local_addr, timeout=2.0)
            c2 = socket.create_connection(proxy.local_addr, timeout=2.0)
            results: list[bytes] = []
            errors: list[BaseException] = []
            barrier = threading.Barrier(2)

            def _send_and_wait(sock: socket.socket, byte_val: bytes) -> None:
                try:
                    barrier.wait(timeout=2.0)
                    sock.sendall(byte_val * payload_size)
                    results.append(_recv_exact(sock, 1, timeout=4.0))
                except BaseException as exc:
                    errors.append(exc)

            try:
                t1 = threading.Thread(target=_send_and_wait, args=(c1, b"A"))
                t2 = threading.Thread(target=_send_and_wait, args=(c2, b"B"))
                t0 = time.monotonic()
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)
                elapsed = time.monotonic() - t0
            finally:
                c1.close()
                c2.close()

            assert errors == []
            assert results == [b"K", b"K"]
            # Total 6,000 B at 10,000 B/s needs ~0.60 s (two unshared caps would finish in ~0.30 s).
            assert elapsed >= 0.48
            aggregate_kbps = (2 * payload_size * 8.0) / (elapsed * 1000.0)
            assert aggregate_kbps <= rate_kbps * 1.25
    finally:
        stop_srv.set()
        srv_thread.join(timeout=2.0)
        server_sock.close()
        for conn in srv_conns:
            try:
                conn.close()
            except OSError:
                pass


def test_tcp_fault_proxy_cut_epoch_invalidates_inflight_and_queued_connects(monkeypatch) -> None:
    """A ``cut()`` + ``restore()`` cycle closes both in-flight upstream connects and cut-period clients so zero
    cut-period bytes ever reach upstream after ``restore()``.
    """
    received_bytes: list[bytes] = []
    rec_lock = threading.Lock()
    stop_srv = threading.Event()
    srv_conns: list[socket.socket] = []

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    srv.settimeout(0.05)

    def _echo_and_record(conn: socket.socket) -> None:
        conn.settimeout(0.1)
        try:
            while not stop_srv.is_set():
                try:
                    data = conn.recv(65536)
                except TimeoutError:
                    continue
                except OSError:
                    return
                if not data:
                    return
                with rec_lock:
                    received_bytes.append(data)
                conn.sendall(data)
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
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            srv_conns.append(conn)
            threading.Thread(target=_echo_and_record, args=(conn,), daemon=True).start()

    srv_thread = threading.Thread(target=_serve, daemon=True)
    srv_thread.start()

    real_create_connection = socket.create_connection
    entered_connect = threading.Event()
    release_connect = threading.Event()
    stall_state = {"armed": True}
    srv_addr = srv.getsockname()[:2]

    def _stalled_create_connection(address, *args, **kwargs):
        if address == srv_addr and stall_state["armed"]:
            stall_state["armed"] = False
            entered_connect.set()
            release_connect.wait(timeout=3.0)
        return real_create_connection(address, *args, **kwargs)

    try:
        with LinkFaultRelay.tcp_proxy(srv_addr) as proxy:
            monkeypatch.setattr(socket, "create_connection", _stalled_create_connection)

            # 1. Start a client whose upstream connect stalls inside create_connection.
            c_inflight = real_create_connection(proxy.local_addr, timeout=2.0)
            c_during_cut: socket.socket | None = None
            c_after: socket.socket | None = None
            try:
                c_inflight.sendall(b"STALE-INFLIGHT")
                assert entered_connect.wait(timeout=2.0)

                # 2. Cut while c_inflight is connecting upstream: c_inflight closes immediately, and a client
                #    connecting during cut closes even while the first connect worker is still stalled.
                proxy.cut()
                c_inflight.settimeout(0.5)
                try:
                    assert c_inflight.recv(64) == b""
                except ConnectionResetError:
                    pass

                c_during_cut = real_create_connection(proxy.local_addr, timeout=2.0)
                try:
                    c_during_cut.sendall(b"STALE-CUT")
                except OSError:
                    pass
                c_during_cut.settimeout(0.5)
                try:
                    assert c_during_cut.recv(64) == b""
                except ConnectionResetError:
                    pass

                # 3. Restore BEFORE releasing c_inflight's stalled create_connection; epoch mismatch must still drop it.
                proxy.restore()
                release_connect.set()
                time.sleep(0.08)

                # 4. A fresh post-restore connection succeeds cleanly.
                c_after = real_create_connection(proxy.local_addr, timeout=2.0)
                c_after.sendall(b"FRESH-OK")
                assert _recv_exact(c_after, 8) == b"FRESH-OK"
            finally:
                release_connect.set()
                for sock in (c_inflight, c_during_cut, c_after):
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
    finally:
        stop_srv.set()
        srv_thread.join(timeout=2.0)
        srv.close()
        for conn in srv_conns:
            try:
                conn.close()
            except OSError:
                pass

    combined = b"".join(received_bytes)
    assert b"STALE-INFLIGHT" not in combined
    assert b"STALE-CUT" not in combined
    assert combined == b"FRESH-OK"


def test_udp_push_ipv6_wildcard_coexists_with_ipv4_on_same_port() -> None:
    """``LinkFaultRelay.udp_push`` sets ``IPV6_V6ONLY`` on IPv6 sockets so ``::`` and ``127.0.0.1`` coexist on one port."""
    try:
        v6_client = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        v6_client.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 loopback unavailable on this host")

    v4_client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    v6_peer = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    v4_peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        v4_client.bind(("127.0.0.1", 0))
        v6_peer.bind(("::1", 0))
        v4_peer.bind(("127.0.0.1", 0))
        for sock in (v6_client, v4_client, v6_peer, v4_peer):
            sock.settimeout(2.0)

        # Find a port free on both IPv6 :: and IPv4 127.0.0.1.
        shared_port = 0
        for _ in range(32):
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.bind(("127.0.0.1", 0))
                cand = int(probe.getsockname()[1])
            with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as probe6:
                try:
                    probe6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                    probe6.bind(("::", cand))
                except OSError:
                    continue
                shared_port = cand
                break
        assert shared_port > 0

        with (
            LinkFaultRelay.udp_push(("::", shared_port), v6_client.getsockname()[:2], peer_host="::1") as relay_v6,
            LinkFaultRelay.udp_push(
                ("127.0.0.1", shared_port), v4_client.getsockname()[:2], peer_host="127.0.0.1"
            ) as relay_v4,
        ):
            assert relay_v6.local_addr == ("::", shared_port)
            assert relay_v4.local_addr == ("127.0.0.1", shared_port)
            v6_peer.sendto(b"only-v6", ("::1", shared_port))
            v4_peer.sendto(b"only-v4", ("127.0.0.1", shared_port))
            assert v6_client.recvfrom(4096)[0] == b"only-v6"
            assert v4_client.recvfrom(4096)[0] == b"only-v4"
    finally:
        for sock in (v6_client, v4_client, v6_peer, v4_peer):
            sock.close()


def test_udp_push_rejects_mixed_family_peer_host_on_setup_and_update() -> None:
    """``LinkFaultRelay.udp_push`` and :meth:`LinkFaultRelay.set_peer_host` reject IPv4/IPv6 family mismatches."""
    # Setup rejects IPv6 peer_host on IPv4 bind and IPv4 (or IPv4-mapped) peer_host on IPv6-only bind.
    for bad_v6 in ("::1", "2001:db8::1", "fe80::1%lo", "::ffff:127.0.0.1"):
        with pytest.raises(ValueError, match="IPv6"):
            LinkFaultRelay.udp_push(("0.0.0.0", 0), ("127.0.0.1", 55551), peer_host=bad_v6)
    for bad_v4 in ("127.0.0.1", "192.0.2.1", "::ffff:127.0.0.1"):
        with pytest.raises(ValueError, match="IPv4"):
            LinkFaultRelay.udp_push(("::", 0), ("127.0.0.1", 55551), peer_host=bad_v4)

    # Live set_peer_host() rejects mixed-family updates without disturbing existing forwarding.
    v4_client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    v4_peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        v4_client.bind(("127.0.0.1", 0))
        v4_peer.bind(("127.0.0.1", 0))
        v4_client.settimeout(2.0)
        with LinkFaultRelay.udp_push(("127.0.0.1", 0), v4_client.getsockname()[:2], peer_host="127.0.0.1") as relay:
            assert relay.local_addr is not None
            with pytest.raises(ValueError, match="IPv6"):
                relay.set_peer_host("::1")
            v4_peer.sendto(b"still-v4", relay.local_addr)
            assert v4_client.recvfrom(4096)[0] == b"still-v4"
    finally:
        v4_client.close()
        v4_peer.close()


def test_udp_push_ipv6_rejects_mixed_family_set_peer_host() -> None:
    """Live :meth:`LinkFaultRelay.set_peer_host` on an IPv6-only UDP push relay rejects IPv4 and IPv4-mapped hosts."""
    try:
        v6_client = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        v6_client.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 loopback unavailable on this host")

    v6_peer = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
    try:
        v6_peer.bind(("::1", 0))
        v6_client.settimeout(2.0)
        with LinkFaultRelay.udp_push(("::1", 0), v6_client.getsockname()[:2], peer_host="::1") as relay6:
            assert relay6.local_addr is not None
            for bad_v4 in ("127.0.0.1", "::ffff:127.0.0.1"):
                with pytest.raises(ValueError, match="IPv4"):
                    relay6.set_peer_host(bad_v4)
            v6_peer.sendto(b"still-v6", relay6.local_addr)
            assert v6_client.recvfrom(4096)[0] == b"still-v6"
    finally:
        v6_client.close()
        v6_peer.close()
