Each peer lives in one folder, `<name>/`, with its runner, its pin, and its image or program.

- The docstring of [`__init__.py`](__init__.py) states the layout. Read it before adding a peer or a file to one.
- The replay, `nexus_uav.px4.replay`, keeps its parts in [`px4_sitl/replay.py`](px4_sitl/replay.py) and needs the extra
  `nexus-uav[replay]`. [`docs/guide/replaying-a-flight.md`](../../../docs/guide/replaying-a-flight.md) states what it sends and leaves out.
- The replay's layer declares the Micro XRCE-DDS agent peer, [`xrce_agent/`](xrce_agent/), whose first start builds
  its image.
- The host companion peer, [`companion/`](companion/), runs `mavp2p`, `mediamtx`, and camera advertising with the
  `nexus-uav[companion]` extra.
