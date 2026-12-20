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
