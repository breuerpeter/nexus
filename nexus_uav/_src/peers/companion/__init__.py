"""The companion peer: host MAVLink routing and camera streaming without an emulator.

:mod:`.runner` runs ``mavp2p``, a MAVLink router that serves a ground station over Transmission Control Protocol
(TCP), bridges it to the autopilot over the run's serial link, and pushes vehicle telemetry to User Datagram
Protocol (UDP) port 14550 on the host. :mod:`.camera` runs ``mediamtx`` and ``ffmpeg`` to expose wired cameras as
Real Time Streaming Protocol (RTSP) streams and advertise them on the MAVLink camera protocol. :mod:`.http_server`
serves MAVLink Camera Definition Extensible Markup Language (XML) files, companion metadata, and captured still
images over Hypertext Transfer Protocol (HTTP) alongside optional custom read-only routes. :mod:`.media` holds
pure-Python clock overlays, Portable Network Graphics (PNG) capture writing, MAVLink v1 and v2 frame parsing,
and plain or gzip-compressed ``.tlog`` telemetry recording. :mod:`.remote_id` provides
:class:`~nexus_uav._src.peers.companion.remote_id.RemoteIdResponder` for MAVLink Open Drone ID heartbeats and
operator-system intake. :mod:`.fake` ships :class:`CompanionFake`, the in-process stand-in for tests without
external binaries. Each served port counts upward from the run's instance using the base ports below.
"""

from __future__ import annotations

from .fake import CompanionFake

GCS_PORT = 5790
"""Host TCP port for instance 0's Ground Control Station (GCS) link, bound on all interfaces."""
RTSP_PORT = 8554
"""Host TCP port for instance 0's Real Time Streaming Protocol (RTSP) server, bound on all interfaces."""
HTTP_PORT = 8080
"""Host TCP port for instance 0's companion Hypertext Transfer Protocol (HTTP) server, bound on all interfaces."""

__all__ = ["GCS_PORT", "HTTP_PORT", "RTSP_PORT", "CompanionFake"]
