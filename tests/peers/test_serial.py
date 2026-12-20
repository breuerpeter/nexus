"""The serial link the run owns between two peers: bytes written to one end come out of the other, whole and in
order, and a stop ends the relay and both devices. The two ends are the system boundary: the tests open them as a
peer would, as serial devices by path.
"""

import math
import os
import select
import socket
import threading
import time
import tty

import pytest

from nexus_uav._src.peers.relay import LinkFaultRelay
from nexus_uav._src.peers.serial import SerialLink

LINE = "/vehicle/Companion.nexus:serial:autopilot"
"""The USD name of the line a test's link stands for."""


def _open(path: str) -> int:
    """`path` opened as a peer opens its end: read-write, raw, no controlling terminal."""
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY)
    tty.setraw(fd)
    return fd


def _read(fd: int, count: int, seconds: float = 2.0) -> bytes:
    """Up to `count` bytes from `fd`, waiting at most `seconds` for them."""
    out = b""
    while len(out) < count and select.select([fd], [], [], seconds)[0]:
        out += os.read(fd, count - len(out))
    return out


def _is_device(path: str) -> bool:
    """Whether `path` opens as a terminal."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        return os.isatty(fd)
    finally:
        os.close(fd)


def test_bytes_written_to_one_end_come_out_of_the_other_whole_and_in_order():
    """Bytes written to one end come out of the other, whole and in order, both ways.

    Given a link with both ends open, when the first end writes 100 KiB of a counting pattern and the second writes
    `hello`, then the second reads the 100 KiB unchanged and the first reads `hello`.
    """
    link = SerialLink(LINE)
    pattern = bytes(range(256)) * 400
    first, second = _open(link.ends[0]), _open(link.ends[1])
    try:
        writer = threading.Thread(target=lambda: os.write(first, pattern))
        writer.start()
        os.write(second, b"hello")
        seen = (_read(second, len(pattern), 5.0), _read(first, 5))
        writer.join(timeout=5.0)
    finally:
        os.close(first)
        os.close(second)
        link.stop()

    assert seen == (pattern, b"hello")


def test_a_stop_ends_the_relay_and_both_devices():
    """A stop ends the relay and both devices.

    Given a link whose two ends are devices and whose relay is alive, when it stops, then it reads dead and neither
    path opens as a terminal; a second stop changes nothing.
    """
    link = SerialLink(LINE)
    before = ([_is_device(p) for p in link.ends], link.alive())

    link.stop()
    link.stop()

    after = ([_is_device(p) for p in link.ends], link.alive())
    assert (before, after) == (([True, True], True), ([False, False], False))


def test_serial_link_cut_blocks_bytes_and_restore_resumes_transfer():
    """``cut()`` drops traffic in both directions and ``restore()`` resumes normal bidirectional transfer."""
    link = SerialLink(LINE)
    first, second = _open(link.ends[0]), _open(link.ends[1])
    try:
        link.cut()
        assert link.relay.is_cut is True
        os.write(first, b"blocked-a")
        os.write(second, b"blocked-b")
        assert _read(second, 1, seconds=0.15) == b""
        assert _read(first, 1, seconds=0.15) == b""

        link.restore()
        assert link.relay.is_cut is False
        os.write(first, b"after-a")
        os.write(second, b"after-b")
        assert _read(second, 7, seconds=2.0) == b"after-a"
        assert _read(first, 7, seconds=2.0) == b"after-b"
    finally:
        os.close(first)
        os.close(second)
        link.stop()


def test_serial_link_delay_holds_delivery_without_corrupting_order():
    """``set_delay_ms()`` delays delivery in wall time while preserving exact byte order."""
    link = SerialLink(LINE)
    first, second = _open(link.ends[0]), _open(link.ends[1])
    try:
        link.set_delay_ms(120.0)
        assert link.relay.delay_ms == pytest.approx(120.0)
        t0 = time.monotonic()
        os.write(first, b"delayed-payload")
        received = _read(second, len(b"delayed-payload"), seconds=2.0)
        elapsed = time.monotonic() - t0
    finally:
        os.close(first)
        os.close(second)
        link.stop()

    assert received == b"delayed-payload"
    assert elapsed >= 0.10


def test_serial_link_cut_clears_prior_delay_horizon_on_restore():
    """Cutting while delayed chunks wait resets the delay horizon so ``restore()`` doesn't stall."""
    link = SerialLink(LINE)
    first, second = _open(link.ends[0]), _open(link.ends[1])
    try:
        link.set_delay_ms(5000.0)
        os.write(first, b"queued")
        time.sleep(0.05)
        link.cut()
        link.set_delay_ms(0.0)
        link.restore()
        t0 = time.monotonic()
        os.write(first, b"fast")
        received = _read(second, 4, seconds=1.0)
        elapsed = time.monotonic() - t0
    finally:
        os.close(first)
        os.close(second)
        link.stop()

    assert received == b"fast"
    assert elapsed < 0.5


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
