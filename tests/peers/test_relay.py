"""Contract tests for :class:`nexus_uav._src.peers.relay.LinkFaultRelay`."""

from __future__ import annotations

import math
import socket
import threading
import time

import pytest

from nexus_uav._src.peers.relay import LinkFaultRelay


def test_link_fault_relay_udp_datagrams_and_deterministic_drop_rate():
    """``LinkFaultRelay.udp()`` relays bidirectional datagrams and drops deterministically under a fixed seed."""
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(2.0)
    server_addr = server.getsockname()

    def _run_sequence(seed: int) -> list[bytes]:
        received: list[bytes] = []
        with LinkFaultRelay.udp(server_addr, seed=seed) as relay:
            relay.set_drop_rate(0.5)
            client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            client.settimeout(2.0)
            try:
                assert relay.local_addr is not None
                for idx in range(16):
                    client.sendto(f"pkt-{idx:02d}".encode(), relay.local_addr)
                    time.sleep(0.01)
                # Let the last datagram clear the relay before draining so drop_rate never changes mid-sequence.
                time.sleep(0.05)
                server.settimeout(0.15)
                last_peer = None
                while True:
                    try:
                        data, peer = server.recvfrom(4096)
                    except TimeoutError:
                        break
                    received.append(data)
                    last_peer = peer
                # Echo back from server to client through relay once the dropped burst has drained.
                assert last_peer is not None
                relay.set_drop_rate(0.0)
                server.sendto(b"reply:" + received[0], last_peer)
                assert client.recvfrom(4096)[0] == b"reply:" + received[0]
            finally:
                client.close()
        return received

    try:
        first_run = _run_sequence(seed=12345)
        second_run = _run_sequence(seed=12345)
    finally:
        server.close()

    assert first_run == second_run
    assert 0 < len(first_run) < 16


def test_link_fault_relay_rejects_invalid_parameters():
    """Negative, non-finite, boolean, or out-of-range parameters raise ``ValueError``."""
    relay = LinkFaultRelay()
    for bad_delay in (-1.0, math.nan, math.inf, True, "10"):
        with pytest.raises(ValueError, match="non-negative"):
            relay.set_delay_ms(bad_delay)  # type: ignore[arg-type]
    for bad_rate in (1.5, -0.1, math.nan, math.inf, True, "0.5"):
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            relay.set_drop_rate(bad_rate)  # type: ignore[arg-type]


def test_link_fault_relay_udp_rejects_spoofed_sender_and_preserves_delayed_reply_recipient():
    """Connected remote User Datagram Protocol (UDP) socket rejects unrelated senders and keeps delayed replies bound."""
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(2.0)
    server_addr = server.getsockname()

    client_a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client_b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    spoofer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client_a.bind(("127.0.0.1", 0))
    client_b.bind(("127.0.0.1", 0))
    spoofer.bind(("127.0.0.1", 0))
    client_a.settimeout(2.0)
    client_b.settimeout(0.25)

    try:
        with LinkFaultRelay.udp(server_addr) as relay:
            assert relay.local_addr is not None
            client_a.sendto(b"from-a", relay.local_addr)
            req, relay_right_addr = server.recvfrom(4096)
            assert req == b"from-a"

            # Connected remote socket drops datagrams from unrelated senders.
            spoofer.sendto(b"spoofed", relay_right_addr)
            client_a.settimeout(0.15)
            with pytest.raises(TimeoutError):
                client_a.recvfrom(4096)
            client_a.settimeout(2.0)

            # Queue a delayed reply for client A, then have client B send before the delay expires.
            relay.set_delay_ms(140.0)
            server.sendto(b"reply-for-a", relay_right_addr)
            time.sleep(0.03)
            client_b.sendto(b"from-b", relay.local_addr)

            assert client_a.recvfrom(4096)[0] == b"reply-for-a"
            with pytest.raises(TimeoutError):
                client_b.recvfrom(4096)
    finally:
        server.close()
        client_a.close()
        client_b.close()
        spoofer.close()


def test_link_fault_relay_udp_bidirectional_drops_are_independent_per_direction():
    """Simultaneous bidirectional traffic under a fixed seed reproduces both drop sets independently."""
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server_addr = server.getsockname()

    def _run_both_ways(seed: int) -> tuple[list[bytes], list[bytes]]:
        to_server: list[bytes] = []
        to_client: list[bytes] = []
        with LinkFaultRelay.udp(server_addr, seed=seed) as relay:
            assert relay.local_addr is not None
            client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            client.settimeout(2.0)
            server.settimeout(2.0)
            try:
                client.sendto(b"init", relay.local_addr)
                _, relay_right_addr = server.recvfrom(4096)

                relay.set_drop_rate(0.5)
                for idx in range(20):
                    client.sendto(f"c2s-{idx:02d}".encode(), relay.local_addr)
                    server.sendto(f"s2c-{idx:02d}".encode(), relay_right_addr)
                    time.sleep(0.005)
                time.sleep(0.05)

                server.settimeout(0.12)
                while True:
                    try:
                        to_server.append(server.recvfrom(4096)[0])
                    except TimeoutError:
                        break
                client.settimeout(0.12)
                while True:
                    try:
                        to_client.append(client.recvfrom(4096)[0])
                    except TimeoutError:
                        break
            finally:
                client.close()
        return to_server, to_client

    try:
        run_one = _run_both_ways(seed=4242)
        run_two = _run_both_ways(seed=4242)
    finally:
        server.close()

    assert run_one == run_two
    assert 0 < len(run_one[0]) < 20
    assert 0 < len(run_one[1]) < 20


def test_link_fault_relay_blocking_socketpair_backpressure_cut_and_half_close():
    """Blocking stream sockets don't stall reverse traffic, ``stop()``, or delayed half-close drains."""
    left_app, left_relay = socket.socketpair()
    right_relay, right_app = socket.socketpair()
    try:
        # Shrink buffers so a stalled right_app fills the pipe quickly.
        for sock in (left_relay, right_relay, left_app, right_app):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        left_app.settimeout(2.0)
        right_app.settimeout(2.0)

        with LinkFaultRelay(left_relay, right_relay) as relay:
            # Fill right_relay -> right_app without draining right_app.
            left_app.settimeout(0.2)
            try:
                for _ in range(32):
                    left_app.sendall(b"X" * 4096)
            except TimeoutError:
                pass
            left_app.settimeout(2.0)

            # Reverse direction stays live while forward direction stalls on backpressure.
            right_app.sendall(b"reverse-ok")
            assert left_app.recv(10) == b"reverse-ok"

            # cut() clears backpressured pending bytes and stop() completes promptly.
            relay.cut()
            t0 = time.monotonic()
            relay.stop()
            assert time.monotonic() - t0 < 2.0
            assert not relay.alive()
    finally:
        for sock in (left_app, left_relay, right_relay, right_app):
            sock.close()

    # Half-close with delay: request still arrives after client SHUT_WR and reverse response still returns.
    c_app, c_relay = socket.socketpair()
    s_relay, s_app = socket.socketpair()
    try:
        c_app.settimeout(2.0)
        s_app.settimeout(2.0)
        with LinkFaultRelay(c_relay, s_relay) as relay:
            relay.set_delay_ms(100.0)
            c_app.sendall(b"delayed-req")
            c_app.shutdown(socket.SHUT_WR)
            received = b""
            while len(received) < len(b"delayed-req"):
                chunk = s_app.recv(64)
                if not chunk:
                    break
                received += chunk
            assert received == b"delayed-req"
            assert s_app.recv(16) == b""

            s_app.sendall(b"delayed-resp")
            s_app.shutdown(socket.SHUT_WR)
            reply = b""
            while True:
                chunk = c_app.recv(64)
                if not chunk:
                    break
                reply += chunk
            assert reply == b"delayed-resp"
    finally:
        for sock in (c_app, c_relay, s_relay, s_app):
            sock.close()


def test_link_fault_relay_cut_restore_atomicity_timeout_sockets_broken_pipe_and_mixed_endpoints():
    """Immediate ``restore()`` drains cut-period input, timeout sockets stay nonblocking, broken pipes don't fail reverse traffic, and mixed endpoints raise."""
    # 1. Immediate cut -> write -> restore with zero sleep discards cut-period data atomically.
    c_app, c_relay = socket.socketpair()
    s_relay, s_app = socket.socketpair()
    try:
        c_app.settimeout(2.0)
        s_app.settimeout(2.0)
        c_relay.settimeout(10.0)
        s_relay.settimeout(10.0)
        with LinkFaultRelay(c_relay, s_relay) as relay:
            relay.cut()
            c_app.sendall(b"dropped-during-cut")
            relay.restore()
            c_app.sendall(b"live-after-restore")
            assert s_app.recv(64) == b"live-after-restore"

            # 2. Timeout-mode sockets stay genuinely nonblocking under backpressure and restore timeout on stop().
            for sock in (c_app, c_relay, s_relay, s_app):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            c_app.settimeout(0.2)
            try:
                for _ in range(32):
                    c_app.sendall(b"Z" * 4096)
            except TimeoutError:
                pass
            c_app.settimeout(2.0)
            s_app.sendall(b"rev-timeout-ok")
            assert c_app.recv(14) == b"rev-timeout-ok"

            # 3. Broken pipe on one direction doesn't trigger BufferError and keeps reverse traffic working.
            relay.cut()
            relay.restore()
            s_app.shutdown(socket.SHUT_RD)
            c_app.sendall(b"triggers-epipe")
            time.sleep(0.05)
            s_app.sendall(b"reverse-after-epipe")
            assert c_app.recv(19) == b"reverse-after-epipe"
            assert relay.alive()
        assert c_relay.gettimeout() == pytest.approx(10.0)
        assert s_relay.gettimeout() == pytest.approx(10.0)
    finally:
        for sock in (c_app, c_relay, s_relay, s_app):
            sock.close()

    # 4. Mixed datagram and stream endpoints raise ValueError.
    dgram_a, dgram_b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    stream_a, stream_b = socket.socketpair()
    try:
        with pytest.raises(ValueError, match="datagram"):
            LinkFaultRelay(dgram_a, stream_a)
    finally:
        for sock in (dgram_a, dgram_b, stream_a, stream_b):
            sock.close()

    # 5. Delayed queue participates in backpressure so queued bytes stay bounded during long latency.
    p_app, p_relay = socket.socketpair()
    q_relay, q_app = socket.socketpair()
    try:
        with LinkFaultRelay(p_relay, q_relay) as relay:
            relay.set_delay_ms(5000.0)
            p_app.settimeout(0.2)
            try:
                for _ in range(32):
                    p_app.sendall(b"Q" * 16384)
            except TimeoutError:
                pass
            time.sleep(0.05)
            assert relay._queued_bytes[1] <= 131072
    finally:
        for sock in (p_app, p_relay, q_relay, q_app):
            sock.close()


def test_link_fault_relay_defers_half_close_while_cut_and_bounds_restore_drain(monkeypatch):
    """``shutdown(SHUT_WR)`` waits until ``restore()``, and ``restore()`` returns promptly under heavy datagram load."""
    c_app, c_relay = socket.socketpair()
    s_relay, s_app = socket.socketpair()
    try:
        s_app.settimeout(0.15)
        with LinkFaultRelay(c_relay, s_relay) as relay:
            relay.cut()
            c_app.shutdown(socket.SHUT_WR)
            # Peer gets a silent cut (timeout), not an immediate end-of-file, until the link restores.
            with pytest.raises(TimeoutError):
                s_app.recv(16)
            s_app.settimeout(2.0)
            relay.restore()
            assert s_app.recv(16) == b""
    finally:
        for sock in (c_app, c_relay, s_relay, s_app):
            sock.close()

    # 2. restore() drains a 320-datagram cut-period backlog before resuming forwarding.
    backlog_server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    backlog_server.bind(("127.0.0.1", 0))
    backlog_server.settimeout(2.0)
    try:
        with LinkFaultRelay.udp(backlog_server.getsockname()) as relay:
            assert relay.local_addr is not None
            sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                relay.cut()
                for idx in range(320):
                    sender.sendto(f"stale-{idx:03d}".encode(), relay.local_addr)
                relay.restore()
                sender.sendto(b"fresh-after-320", relay.local_addr)
                got = backlog_server.recvfrom(4096)[0]
                assert got == b"fresh-after-320"
            finally:
                sender.close()
    finally:
        backlog_server.close()

    # 3. Deterministic continuously readable datagram source doesn't hang restore(), verified via bounded join.
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    try:
        with LinkFaultRelay.udp(server.getsockname()) as relay:
            relay.cut()
            reads = {"n": 0}
            escape_reader = threading.Event()

            def _infinite_reader() -> tuple[bytes, object]:
                if escape_reader.is_set():
                    raise BlockingIOError
                reads["n"] += 1
                return b"flood", ("127.0.0.1", 9999)

            with relay._lock:
                assert relay._readers is not None
                relay._readers = (_infinite_reader, relay._readers[1])

            restore_thread = threading.Thread(target=relay.restore, daemon=True)
            restore_thread.start()
            restore_thread.join(timeout=2.0)
            if restore_thread.is_alive():
                escape_reader.set()
                restore_thread.join(timeout=2.0)
                pytest.fail("restore() hung under a continuously readable datagram source")
            assert reads["n"] > 0
            assert not relay.is_cut
    finally:
        server.close()

    # 3b. A cut-period byte-stream backlog larger than the fallback drain budget drains via FIONREAD before restore() resumes.
    import array
    import fcntl
    import termios

    import nexus_uav._src.core.relay as relay_mod

    monkeypatch.setattr(relay_mod, "_MIN_RESTORE_DRAIN_BUDGET", 4096)
    s_app, s_relay = socket.socketpair()
    t_relay, t_app = socket.socketpair()
    try:
        s_app.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 524288)
        s_relay.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 524288)
        t_app.settimeout(2.0)
        # Attach raw integer descriptors so SO_RCVBUF isn't queried and only FIONREAD can expand the 4 KiB budget.
        with LinkFaultRelay(s_relay.fileno(), t_relay.fileno()) as relay:
            relay.cut()
            with relay._lock:
                s_app.settimeout(0.05)
                try:
                    for _ in range(24):
                        s_app.send(b"S" * 8192)
                except TimeoutError:
                    pass
                s_app.settimeout(2.0)
                queued = array.array("i", [0])
                fcntl.ioctl(s_relay.fileno(), termios.FIONREAD, queued)
                # Exceed one 64 KiB read chunk and confirm FIONREAD expands the 4 KiB fallback budget.
                assert queued[0] > 65536
                assert relay._drain_budget(0) >= queued[0]
            relay.restore()
            s_app.sendall(b"AFTER-BIG-STREAM")
            assert t_app.recv(64) == b"AFTER-BIG-STREAM"
    finally:
        for sock in (s_app, s_relay, t_relay, t_app):
            sock.close()

    # 4. Natural worker exit restores endpoint modes before reattaching and clears readers so restore() won't block.
    a1, b1 = socket.socketpair()
    a2, b2 = socket.socketpair()
    a3, b3 = socket.socketpair()
    try:
        relay = LinkFaultRelay(b1, a2)
        a1.shutdown(socket.SHUT_WR)
        b2.shutdown(socket.SHUT_WR)
        deadline = time.monotonic() + 2.0
        while relay.alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not relay.alive()
        # Both endpoints restore immediately on natural worker exit, before any re-attach.
        assert b1.gettimeout() is None
        assert a2.gettimeout() is None
        relay.cut()
        t0 = time.monotonic()
        relay.restore()  # must not block reading the restored blocking socket
        assert time.monotonic() - t0 < 1.0

        # Reattach overlapping blocking b1 alongside fresh a3: b1 must remain nonblocking while attached.
        relay.attach(b1, a3)
        try:
            assert b1.gettimeout() == 0.0
            assert a3.gettimeout() == 0.0
        finally:
            relay.stop()
        assert b1.gettimeout() is None
        assert a3.gettimeout() is None
    finally:
        for sock in (a1, b1, a2, b2, a3, b3):
            sock.close()


def test_link_fault_relay_udp_dropped_packet_from_second_client_preserves_original_client_addr():
    """A datagram dropped under 100% loss never overwrites the learned client return address."""
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client_a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client_b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        server.bind(("127.0.0.1", 0))
        client_a.bind(("127.0.0.1", 0))
        client_b.bind(("127.0.0.1", 0))
        server.settimeout(2.0)
        client_a.settimeout(2.0)
        client_b.settimeout(0.15)

        with LinkFaultRelay.udp(server.getsockname()[:2]) as relay:
            assert relay.local_addr is not None
            client_a.sendto(b"req-A", relay.local_addr)
            req, relay_right_addr = server.recvfrom(4096)
            assert req == b"req-A"

            # Under 100% loss, the relay drops B's datagram and doesn't hijack A's return address.
            relay.set_drop_rate(1.0)
            client_b.sendto(b"dropped-B", relay.local_addr)
            server.settimeout(0.12)
            with pytest.raises(TimeoutError):
                server.recvfrom(4096)
            server.settimeout(2.0)

            # Once loss clears and server replies to A's request, A receives it and B receives nothing.
            relay.set_drop_rate(0.0)
            server.sendto(b"reply-A", relay_right_addr)
            assert client_a.recvfrom(4096)[0] == b"reply-A"
            with pytest.raises(TimeoutError):
                client_b.recvfrom(4096)
    finally:
        server.close()
        client_a.close()
        client_b.close()
