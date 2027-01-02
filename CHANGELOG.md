# Changelog

## [0.24.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.23.0...nexus-uav-v0.24.0) (2027-01-02)


### Features

* **assets:** add procedural thin-branch forest, sloped terrain, and 3DGS splat scene authors ([#612](https://github.com/breuerpeter/nexus/issues/612)) ([f4571c0](https://github.com/breuerpeter/nexus/commit/f4571c06f910ccb9a69d25005c317dc955582b32))
* **flight:** add propeller translational lift, axial inflow, and voltage-compensated ESC mode ([#594](https://github.com/breuerpeter/nexus/issues/594)) ([aa8b72b](https://github.com/breuerpeter/nexus/commit/aa8b72b91dd89c0a8442713c8335d208abe1d15b)), closes [#589](https://github.com/breuerpeter/nexus/issues/589)
* **gimbal:** make GimbalDevice status flags and device metadata configurable ([#613](https://github.com/breuerpeter/nexus/issues/613)) ([76ca787](https://github.com/breuerpeter/nexus/commit/76ca7873d442c7c3a7b53371fed92d17a6e95450))
* **ouster:** add RNG19_RFL8_SIG16_NIR16_DUAL dual-return packet and server support ([#616](https://github.com/breuerpeter/nexus/issues/616)) ([b260071](https://github.com/breuerpeter/nexus/commit/b260071d6546fa936f5cbdfe1297d22e7ac343e6))
* **peers:** add generic QemuArm64Peer and QemuArm64Fake in nexus_uav.companion ([#622](https://github.com/breuerpeter/nexus/issues/622)) ([aa9372d](https://github.com/breuerpeter/nexus/commit/aa9372d30236829362ae4dc1ec021662e57e42fa)), closes [#592](https://github.com/breuerpeter/nexus/issues/592)
* **px4:** add GPS yaw, distance sensor, and obstacle distance bridge ([#610](https://github.com/breuerpeter/nexus/issues/610)) ([f7fef27](https://github.com/breuerpeter/nexus/commit/f7fef27c71753dadebece4f5a5c4aa334264d871))
* **px4:** add RangefinderSensor and external ESC_INFO/ESC_STATUS telemetry bridge ([#615](https://github.com/breuerpeter/nexus/issues/615)) ([4c51b36](https://github.com/breuerpeter/nexus/commit/4c51b367ec4ca7069913681ffa9340cdbef50190))
* **rl:** expand domain randomization and add success-driven curriculum ([#605](https://github.com/breuerpeter/nexus/issues/605)) ([dc386c9](https://github.com/breuerpeter/nexus/commit/dc386c9026c2e6c02c6e9849bebe989fecdac3da))
* **runtime:** add C++ ONNX safety-guarded policy runtime for amd64 and arm64 ([#609](https://github.com/breuerpeter/nexus/issues/609)) ([c629e4f](https://github.com/breuerpeter/nexus/commit/c629e4f7ead41d0f11d184b782332dcc6802e359))
* **sim2real:** add vehicle-agnostic PX4 ULog scorer and bounded aerodynamic calibrator ([#623](https://github.com/breuerpeter/nexus/issues/623)) ([6f0d6f5](https://github.com/breuerpeter/nexus/commit/6f0d6f5707422020d834776cb28f0d8036c2dca0)), closes [#591](https://github.com/breuerpeter/nexus/issues/591)


### Bug Fixes

* **ci:** raise cpu-sitl timeout to 45 minutes and save PX4 cache before tests ([#601](https://github.com/breuerpeter/nexus/issues/601)) ([1f4745a](https://github.com/breuerpeter/nexus/commit/1f4745a87e3cd584f76afd1ec3bb80ef5af05090)), closes [#600](https://github.com/breuerpeter/nexus/issues/600)
* **logging:** bound Rerun recording size per second without dropping rows ([#607](https://github.com/breuerpeter/nexus/issues/607)) ([3c3ded4](https://github.com/breuerpeter/nexus/commit/3c3ded4a1e307a9fbe59902715b2f9481761ed72))
* **sensors:** apply site mount rotation in MagSensor ([#606](https://github.com/breuerpeter/nexus/issues/606)) ([640c634](https://github.com/breuerpeter/nexus/commit/640c634c19b58186712b5e83d4eb723c13b74a10))

## [0.23.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.22.0...nexus-uav-v0.23.0) (2026-12-28)


### Features

* **px4:** expand OffboardClient MAVLink protocol capabilities ([#581](https://github.com/breuerpeter/nexus/issues/581)) ([0716f5c](https://github.com/breuerpeter/nexus/commit/0716f5cab91acdc124392676293082179e70b7b9))
* **vehicle:** support NexusDragAPI in RotorPropulsion and author airframe drag on astro_max_base ([#583](https://github.com/breuerpeter/nexus/issues/583)) ([14a4d73](https://github.com/breuerpeter/nexus/commit/14a4d738e1a8129814ff246326064989a0ee1934))


### Bug Fixes

* **gimbal:** ignore srcSystem 0 when latching autopilot system ID ([#585](https://github.com/breuerpeter/nexus/issues/585)) ([a0077bb](https://github.com/breuerpeter/nexus/commit/a0077bb5ba0cf535e3849a6bce3ef30398fc41af))

## [0.22.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.21.0...nexus-uav-v0.22.0) (2026-12-27)


### Features

* **api:** default wait timeouts from Sim.wait_timeout ([#555](https://github.com/breuerpeter/nexus/issues/555)) ([658585e](https://github.com/breuerpeter/nexus/commit/658585e83cbf40384b5f1be3f2b617a6de9ce605))
* **examples:** add ONNX policy driver and safety guard for PX4 offboard ([#561](https://github.com/breuerpeter/nexus/issues/561)) ([d687a83](https://github.com/breuerpeter/nexus/commit/d687a8341ce1bba57691aba103575ab997ca5d5d))
* **peers:** add AppContainerPeer with two-pass sibling port discovery ([#556](https://github.com/breuerpeter/nexus/issues/556)) ([da6925e](https://github.com/breuerpeter/nexus/commit/da6925eb2fa1e95f73858e939a8d5878f703adc7))
* **peers:** add OusterUdpPeer for OS1 UDP lidar/IMU streaming and HTTP config ([#562](https://github.com/breuerpeter/nexus/issues/562)) ([c18d026](https://github.com/breuerpeter/nexus/commit/c18d026c658a08987c89da9655fd5c53a7c4f0fb))
* **px4:** add lockstep exchange_timeout pause, opt-in ptrace, and px4_command ([#577](https://github.com/breuerpeter/nexus/issues/577)) ([9da32ca](https://github.com/breuerpeter/nexus/commit/9da32caa9ad20f8843af6bbd519c0f704fa6e8e3))
* **recording:** log run-ending exceptions in scripts, Loop, and pytest ([#566](https://github.com/breuerpeter/nexus/issues/566)) ([f261330](https://github.com/breuerpeter/nexus/commit/f2613300d39c5ae6acb78fa77cb751e4b0aee70e)), closes [#462](https://github.com/breuerpeter/nexus/issues/462)
* **rl:** add per-env propulsion domain randomization and privileged critic support ([#565](https://github.com/breuerpeter/nexus/issues/565)) ([4052bc0](https://github.com/breuerpeter/nexus/commit/4052bc04e336a31feaeea6aaf9b9c1dab23ab015))
* **rl:** add teacher-student DAgger distillation and ONNX export ([#573](https://github.com/breuerpeter/nexus/issues/573)) ([87f1ffe](https://github.com/breuerpeter/nexus/commit/87f1ffeaeb8e7abf796be26494b1b82a16f3d4a8))
* **rollout:** support NexusDragAPI and NexusBatteryAPI in rollout_open_loop ([#578](https://github.com/breuerpeter/nexus/issues/578)) ([ca0027b](https://github.com/breuerpeter/nexus/commit/ca0027b2d05ed5b4e44c6ef13de3972dc1aa9610))
* **sensors:** add batched depth output to WarpCameraSensor and OptixCameraSensor ([#564](https://github.com/breuerpeter/nexus/issues/564)) ([c06b446](https://github.com/breuerpeter/nexus/commit/c06b4463615a7750169226b007551789e56f7f9c))
* **vehicle:** scope ESC channel uniqueness per controller ([#570](https://github.com/breuerpeter/nexus/issues/570)) ([539741e](https://github.com/breuerpeter/nexus/commit/539741e76afa7ee4e97dbad6a75d97cff702c273))


### Bug Fixes

* **build:** reject peer schema nexusPeer and class name mismatch ([#568](https://github.com/breuerpeter/nexus/issues/568)) ([b182758](https://github.com/breuerpeter/nexus/commit/b1827587c41a101c2d4468a4a520371690a080b5))
* **docs:** set mkdocs edit_uri to edit/main/docs/ ([#571](https://github.com/breuerpeter/nexus/issues/571)) ([6efabeb](https://github.com/breuerpeter/nexus/commit/6efabeb16f1049cd824206197a7b7e484e7d9f51))
* **peers:** harden deferred peer lifecycle and AppContainerPeer edge cases ([#563](https://github.com/breuerpeter/nexus/issues/563)) ([a445101](https://github.com/breuerpeter/nexus/commit/a445101f49c91bfcb10ea99a41ee7246499f67ca))
* **px4:** migrate legacy store layout into fs/ and persist Docker ccache ([#560](https://github.com/breuerpeter/nexus/issues/560)) ([d89713f](https://github.com/breuerpeter/nexus/commit/d89713fc4b96de2af69a55a7b40dd1b358f07c13))
* **recording:** handle partial trailing RRD frame after SIGKILL in hard-kill reader ([#567](https://github.com/breuerpeter/nexus/issues/567)) ([01038c7](https://github.com/breuerpeter/nexus/commit/01038c71068ee9f5fcb6c369a820debd4fec864b)), closes [#449](https://github.com/breuerpeter/nexus/issues/449)
* **sensors:** polish batched Warp/OptiX camera edge cases and Signal(record=False) docs ([#557](https://github.com/breuerpeter/nexus/issues/557)) ([dfd0c00](https://github.com/breuerpeter/nexus/commit/dfd0c00f3f9fe20cb43c26ea364adc5d2a346810))
* **tests:** increase SIGTERM stop timeout and report child stderr on hang ([#576](https://github.com/breuerpeter/nexus/issues/576)) ([bef8004](https://github.com/breuerpeter/nexus/commit/bef8004a5bc3ccbecb3a605e087695521b5a564e))

## [0.21.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.20.1...nexus-uav-v0.21.0) (2026-12-25)


### Features

* **api:** name waited condition in Sim.wait_until errors ([#552](https://github.com/breuerpeter/nexus/issues/552)) ([8a92517](https://github.com/breuerpeter/nexus/commit/8a92517eaa79263315b0dccb434a21e551ed31ba))
* **cli:** add nexus list subcommand for catalog inspection ([#548](https://github.com/breuerpeter/nexus/issues/548)) ([624c522](https://github.com/breuerpeter/nexus/commit/624c5226362ce487a6c0e2dd05fca33c753b3766))
* **px4:** add OffboardClient.param_get to read PX4 parameters ([#553](https://github.com/breuerpeter/nexus/issues/553)) ([6a4383e](https://github.com/breuerpeter/nexus/commit/6a4383e2eb01a3960f625af4723601300466d3be))
* **sensors:** add optix extra, Optix sensor classes, and batched WarpCameraSensor ([#550](https://github.com/breuerpeter/nexus/issues/550)) ([dd4b150](https://github.com/breuerpeter/nexus/commit/dd4b1508a9de3e170e2f2f9dd4a633df4abb71de))


### Bug Fixes

* **peers:** preserve stdout and stderr on failed foreground container and native PX4 builds ([#549](https://github.com/breuerpeter/nexus/issues/549)) ([d603c05](https://github.com/breuerpeter/nexus/commit/d603c05108ad6d5d8fd4415b4f632c9335f592e2))

## [0.20.1](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.20.0...nexus-uav-v0.20.1) (2026-12-24)


### Bug Fixes

* **companion:** fall back to -vsync passthrough on FFmpeg &lt; 5.1 ([#546](https://github.com/breuerpeter/nexus/issues/546)) ([9f15843](https://github.com/breuerpeter/nexus/commit/9f15843552c1696d53126bec3359867aa76a4b0a))

## [0.20.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.19.0...nexus-uav-v0.20.0) (2026-12-24)


### Features

* **px4:** support slot 0 (MAV_0) in nexus:serialSlots and fold [#541](https://github.com/breuerpeter/nexus/issues/541)/[#543](https://github.com/breuerpeter/nexus/issues/543) polish ([#544](https://github.com/breuerpeter/nexus/issues/544)) ([6aec6d7](https://github.com/breuerpeter/nexus/commit/6aec6d7ef33111f8cb0b6ac78c425f838e163845))

## [0.19.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.18.0...nexus-uav-v0.19.0) (2026-12-24)


### Features

* **cli:** add loopback HTTP control endpoint (--control-port) ([#541](https://github.com/breuerpeter/nexus/issues/541)) ([a0a0a6c](https://github.com/breuerpeter/nexus/commit/a0a0a6c5a9183ca1d208cf8646e097164002f029))
* **peers:** add pure-Python SerialBridge peer and fold [#538](https://github.com/breuerpeter/nexus/issues/538)/[#539](https://github.com/breuerpeter/nexus/issues/539) follow-ups ([#540](https://github.com/breuerpeter/nexus/issues/540)) ([8eb7fea](https://github.com/breuerpeter/nexus/commit/8eb7feaba70ada825218a0de487e2036b8cfb42d))


### Bug Fixes

* **peers:** export SerialBridge, reap idle half-closed clients, and unify port checks ([#543](https://github.com/breuerpeter/nexus/issues/543)) ([0c34094](https://github.com/breuerpeter/nexus/commit/0c34094de6407002a34c9474356ff1032a2e98c3))

## [0.18.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.17.0...nexus-uav-v0.18.0) (2026-12-24)


### Features

* **companion:** add clock overlay, tlog recording, and camera capture protocol ([#532](https://github.com/breuerpeter/nexus/issues/532)) ([0cfee70](https://github.com/breuerpeter/nexus/commit/0cfee700f2b3624139bf45c1176accddddc6f7ea))
* **companion:** add PARAM_EXT settings, HTTP camera server, and public fake exports ([#537](https://github.com/breuerpeter/nexus/issues/537)) ([846da81](https://github.com/breuerpeter/nexus/commit/846da818eece0f0716fd5ffbcdfb7046f272d3a0))
* **forces:** add AirframeDrag force element and NexusDragAPI ([#535](https://github.com/breuerpeter/nexus/issues/535)) ([3841b59](https://github.com/breuerpeter/nexus/commit/3841b591976af463f057053df9ef6b933bd69d05))
* **px4:** add per-slot :noforward option and harden companion edge cases ([#539](https://github.com/breuerpeter/nexus/issues/539)) ([542a0c4](https://github.com/breuerpeter/nexus/commit/542a0c4baeb4ffcfaf8ef0edbde51cf9872c4619))
* **rl:** align Nexus-Quad-GoTo-Direct-v0 with stock PX4 rate dynamics ([#533](https://github.com/breuerpeter/nexus/issues/533)) ([4becdb5](https://github.com/breuerpeter/nexus/commit/4becdb521a6af4e78fc84be358be08d96aa6a8bd))


### Bug Fixes

* **px4:** tighten native store guards, replay docs, and policy tour scoring ([#531](https://github.com/breuerpeter/nexus/issues/531)) ([3ca9d83](https://github.com/breuerpeter/nexus/commit/3ca9d8310e16da477e1e68e01f7c797b0d1d2c23))
* **rtx:** align ovrtx lidar local xform to prim Z-up frame ([#536](https://github.com/breuerpeter/nexus/issues/536)) ([d1a3278](https://github.com/breuerpeter/nexus/commit/d1a327822fba977d15169167fb63343443b0bef0))
* **rtx:** warm up render stage before waiting components connect ([#538](https://github.com/breuerpeter/nexus/issues/538)) ([3b3051a](https://github.com/breuerpeter/nexus/commit/3b3051a381660ba65aeae1bd64489a3b27aa8666))

## [0.17.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.16.0...nexus-uav-v0.17.0) (2026-12-22)


### Features

* **companion:** add CompanionFake, macOS arm64 lock, and stream polish ([#530](https://github.com/breuerpeter/nexus/issues/530)) ([8161dfc](https://github.com/breuerpeter/nexus/commit/8161dfc162433ba75f703ec633647fe8c85f2c3e))
* **companion:** add generic MAVLink router and RTSP camera companion peer ([#526](https://github.com/breuerpeter/nexus/issues/526)) ([1b0edc9](https://github.com/breuerpeter/nexus/commit/1b0edc9b921ab8b6671fc953b660d4b77cd893c5))
* **examples:** add px4_policy CTBR offboard demo on quad ([#529](https://github.com/breuerpeter/nexus/issues/529)) ([b7095c8](https://github.com/breuerpeter/nexus/commit/b7095c84eeaf8c783f4d5c31784289c20edffea2))
* **px4:** add native host ProcessPeer backend for Px4Sitl ([#528](https://github.com/breuerpeter/nexus/issues/528)) ([99fccb7](https://github.com/breuerpeter/nexus/commit/99fccb752336e7f1096d24756cf552c7320d1cf3))

## [0.16.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.15.0...nexus-uav-v0.16.0) (2026-12-22)


### Features

* **core:** add FaultTable device slots and late Recorder backfill ([#515](https://github.com/breuerpeter/nexus/issues/515)) ([cbe2c95](https://github.com/breuerpeter/nexus/commit/cbe2c95f61fe4e7cbd6f37dce70d18817104e3ad))
* **examples:** add CTBR policy-to-PX4 Offboard body-rate driver ([#523](https://github.com/breuerpeter/nexus/issues/523)) ([2838eb6](https://github.com/breuerpeter/nexus/commit/2838eb623e535fcbdd2874757229ac34e03ba573))
* **px4:** append source flight ULog beside replay in Rerun recordings ([#524](https://github.com/breuerpeter/nexus/issues/524)) ([b38a983](https://github.com/breuerpeter/nexus/commit/b38a9834b28ff79c8e831b9285ccf15cf2fb7f96))
* **rl:** register Nexus-Quad-GoTo-Direct-v0 and add OffboardClient body-rate streaming ([#522](https://github.com/breuerpeter/nexus/issues/522)) ([6592737](https://github.com/breuerpeter/nexus/commit/65927377bb3ad9b20934995ad94dc2e413ee8b73))
* **sensors:** add WarpCameraSensor adapter over Newton SensorCamera ([#518](https://github.com/breuerpeter/nexus/issues/518)) ([8c92148](https://github.com/breuerpeter/nexus/commit/8c9214897c456e8b248d922e896dc24558de6729))
* **sensors:** add WarpLidarSensor with acquisition-time rolling sweeps ([#519](https://github.com/breuerpeter/nexus/issues/519)) ([b908ded](https://github.com/breuerpeter/nexus/commit/b908deda8f8ca4aa7a0e3cd55e706b7a4b793f20))
* **sim:** proxy exported sim.ports links and record numeric link degradation ([#521](https://github.com/breuerpeter/nexus/issues/521)) ([7f110f4](https://github.com/breuerpeter/nexus/commit/7f110f4df8469509899684fd710697e293d020f3))
* **sim:** support link fault injection and rate_kbps limiting via Sim.inject ([#517](https://github.com/breuerpeter/nexus/issues/517)) ([121037b](https://github.com/breuerpeter/nexus/commit/121037bd08b8c9ca22d30f567317a847a3f7393d))
* **sim:** wire Sim.inject signal fault injection with mid-run CUDA re-capture ([#516](https://github.com/breuerpeter/nexus/issues/516)) ([ce64133](https://github.com/breuerpeter/nexus/commit/ce6413330a354c294da53bed71b8289beda1e90d))
* **vehicle:** add Battery component and PX4 battery telemetry ([#520](https://github.com/breuerpeter/nexus/issues/520)) ([ffa9ec2](https://github.com/breuerpeter/nexus/commit/ffa9ec23f1944a2059855c6ece12b7a3dedd8a96))


### Bug Fixes

* **rl:** exclude duplicate usd-core wheel to prevent pxr ABI segfaults ([#513](https://github.com/breuerpeter/nexus/issues/513)) ([0074299](https://github.com/breuerpeter/nexus/commit/007429965177f932ad0175b2a968be18991a25fc))
* **sim:** polish lidar azimuths, battery test isolation, link proxies, offboard ACKs, and CTBR policy handoffs ([#525](https://github.com/breuerpeter/nexus/issues/525)) ([d22c106](https://github.com/breuerpeter/nexus/commit/d22c1061bdf862147584ffaf6c5c6f78fdc887c7))
* **tests:** eliminate 5 Hz stick-arming quantization flake in PX4 replay test ([#512](https://github.com/breuerpeter/nexus/issues/512)) ([b6d43bc](https://github.com/breuerpeter/nexus/commit/b6d43bcf058d628c3837cec7128e7f7990874244))

## [0.15.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.14.0...nexus-uav-v0.15.0) (2026-12-21)


### Features

* **api:** add batched rollout_open_loop over RotorPropulsion and TickEngine ([#499](https://github.com/breuerpeter/nexus/issues/499)) ([1e46133](https://github.com/breuerpeter/nexus/commit/1e4613335537042026c9593b43776eee630fc420))
* **assets:** add Apache-2.0 quad vehicle from USD primitives ([#501](https://github.com/breuerpeter/nexus/issues/501)) ([a6877c4](https://github.com/breuerpeter/nexus/commit/a6877c4a8c63cf37ad2f51f32d74d6a923404eb3))
* **core:** add BuildContext, single-open USD reader, and uniform from_usd ([#492](https://github.com/breuerpeter/nexus/issues/492)) ([bee6031](https://github.com/breuerpeter/nexus/commit/bee60318b907ff1b5c243d162e3635d7924548d5))
* **core:** add RecordingSink protocol and decouple Loop from Rerun ([#489](https://github.com/breuerpeter/nexus/issues/489)) ([25fcb16](https://github.com/breuerpeter/nexus/commit/25fcb16e511c7aab5782cc27a267085dbd1da67e))
* **core:** generalize signals, outputs, physics, and recorder to (N,) ([#495](https://github.com/breuerpeter/nexus/issues/495)) ([cb63498](https://github.com/breuerpeter/nexus/commit/cb634981bd4ade2f35fc4a84c24d01f05b87bdc8))
* **packaging:** move px4 and rerun to optional extras with base-only CI and ty ([#507](https://github.com/breuerpeter/nexus/issues/507)) ([5154b8e](https://github.com/breuerpeter/nexus/commit/5154b8e9af5a5673f57443c91ca946eeffe45eaa))
* **peers:** add LinkFaultRelay and delegate SerialLink to it ([#503](https://github.com/breuerpeter/nexus/issues/503)) ([accf8ef](https://github.com/breuerpeter/nexus/commit/accf8ef0edbc3d0d9916d46ad0a48a246a37b724))
* **peers:** add per-run peer overrides and external peer selection ([#506](https://github.com/breuerpeter/nexus/issues/506)) ([b417a06](https://github.com/breuerpeter/nexus/commit/b417a061e9433ea75681fc0f3146f18b1f7d5469))
* **peers:** add ProcessPeer base class for host subprocess peers ([#504](https://github.com/breuerpeter/nexus/issues/504)) ([f14aa90](https://github.com/breuerpeter/nexus/commit/f14aa906e4ea756c303a5a932538471fab90740b))
* **peers:** cross-user instance locks, multi-artifact pins, and package receipt ([#502](https://github.com/breuerpeter/nexus/issues/502)) ([6f8503d](https://github.com/breuerpeter/nexus/commit/6f8503d1676579286dcd2f5b7aa782b800133d12))
* **rl:** migrate nexus-rl to RotorPropulsion and RerunRecordingSink ([#500](https://github.com/breuerpeter/nexus/issues/500)) ([bd36728](https://github.com/breuerpeter/nexus/commit/bd36728c4dc33e2bcfa010b84f881d01ed09b9a3))
* **sdk:** expose lazy nexus_uav.sdk and nexus.sinks entry-point discovery ([#505](https://github.com/breuerpeter/nexus/issues/505)) ([70ab817](https://github.com/breuerpeter/nexus/commit/70ab817c80e5af45e5c11ca04c58c1049fedccd4))
* **vehicle:** batch analytic sensors and GroundTruthEstimator across num_envs ([#498](https://github.com/breuerpeter/nexus/issues/498)) ([83f8478](https://github.com/breuerpeter/nexus/commit/83f84788a1754a8675e8abeb3e7d23058bfacd8a))
* **vehicle:** batch propulsion components and export RotorPropulsion ([#497](https://github.com/breuerpeter/nexus/issues/497)) ([a1999ca](https://github.com/breuerpeter/nexus/commit/a1999ca271700e2b96e6f9de4bfacbb974e1d476))


### Bug Fixes

* **build:** check peer recording prerequisites before peer startup ([#510](https://github.com/breuerpeter/nexus/issues/510)) ([3d3fc33](https://github.com/breuerpeter/nexus/commit/3d3fc33031350a08a7108b27aa359dd64a0133d9))
* **core:** tighten multi-world layout, partial reset guard, and CUDA stream ordering ([#496](https://github.com/breuerpeter/nexus/issues/496)) ([a9a06ff](https://github.com/breuerpeter/nexus/commit/a9a06ffe815098b1eb0b3b0f0b35e2c52fabaded))

## [0.14.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.13.0...nexus-uav-v0.14.0) (2026-12-19)


### ⚠ BREAKING CHANGES

* **deps:** Warp 1.20.1 (Warp 1.18+) requires an NVIDIA R580-series driver or newer and a Turing-architecture GPU or newer ([#481](https://github.com/breuerpeter/nexus/issues/481))
* **peers:** retire the Kit render peer, Cesium scene, and unused trimesh dependency ([#476](https://github.com/breuerpeter/nexus/issues/476))
* **px4:** a serial line is PX4's one path to a ground station, with explicit serialSlots ([#460](https://github.com/breuerpeter/nexus/issues/460))

### Features

* **ci:** switch public CDN and scope GPU runner OIDC to environments ([#487](https://github.com/breuerpeter/nexus/issues/487)) ([eaea5a5](https://github.com/breuerpeter/nexus/commit/eaea5a548c3e97177500f4558309ff7f7606d8ce))
* **deps:** upgrade to Newton 1.9.0, Warp 1.20.1, ovnewton 0.3.0, ovrtx 0.7, and Isaac Lab 3.1.0 ([#481](https://github.com/breuerpeter/nexus/issues/481)) ([92beb5e](https://github.com/breuerpeter/nexus/commit/92beb5e59593a6fd432ea89ebb22fcf6447e5019))
* **px4:** a serial line is PX4's one path to a ground station, with explicit serialSlots ([#460](https://github.com/breuerpeter/nexus/issues/460)) ([67286f9](https://github.com/breuerpeter/nexus/commit/67286f9d9933f5c1e51c70de8b4f82dad8cbd551))


### Bug Fixes

* **physics:** enable CPU MuJoCo-C, harden PX4 wire checks, and detect exited peers ([#475](https://github.com/breuerpeter/nexus/issues/475)) ([fa10983](https://github.com/breuerpeter/nexus/commit/fa10983b31faabd197ea4546c77d8035b68a2299))
* **px4:** bump the PX4 pin to breuerpeter/newton @ 87669eb9a77b ([#472](https://github.com/breuerpeter/nexus/issues/472)) ([4be525f](https://github.com/breuerpeter/nexus/commit/4be525f418df5264ce7a8df09034d5508879548d))
* **tests:** stop Px4Fake thread in failed-build cleanup test ([#482](https://github.com/breuerpeter/nexus/issues/482)) ([52e6452](https://github.com/breuerpeter/nexus/commit/52e645212353be08ed9d394f26c03ba9ab6a15e1))


### Code Refactoring

* **peers:** retire the Kit render peer, Cesium scene, and unused trimesh dependency ([#476](https://github.com/breuerpeter/nexus/issues/476)) ([4bbbc85](https://github.com/breuerpeter/nexus/commit/4bbbc855b737358ce4d6d42d16e3da19aebb0797))

## [0.13.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.12.0...nexus-uav-v0.13.0) (2026-12-17)


### Features

* **controllers:** a gimbal controller holds its camera's attitude ([#452](https://github.com/breuerpeter/nexus/issues/452)) ([21edec9](https://github.com/breuerpeter/nexus/commit/21edec91294eb84a19e00e8705da037faada0515))
* **controllers:** the gimbal controller is a MAVLink gimbal device ([#456](https://github.com/breuerpeter/nexus/issues/456)) ([f629852](https://github.com/breuerpeter/nexus/commit/f6298525baa7cf9df343cf4c5cdc11dc45d5c680))
* **px4:** a replay feeds a flight's ULog inputs to PX4 SITL as topics ([#440](https://github.com/breuerpeter/nexus/issues/440)) ([c580d86](https://github.com/breuerpeter/nexus/commit/c580d8633b837e1fa2c038969107bfcd74d24351))
* **px4:** PX4 runs its gimbal manager, and every serial line forwards ([#447](https://github.com/breuerpeter/nexus/issues/447)) ([1e3d694](https://github.com/breuerpeter/nexus/commit/1e3d694b16a38b656ef8dc2caacc6608be34c449))


### Bug Fixes

* **deps:** ulog-rrd&gt;=0.2.1, so Pulsar reads the PX4 log in a recording ([#450](https://github.com/breuerpeter/nexus/issues/450)) ([c28a2e5](https://github.com/breuerpeter/nexus/commit/c28a2e5a4ef1e857cd8d58ecbdfa8c01ef69e963))

## [0.12.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.11.0...nexus-uav-v0.12.0) (2026-11-23)


### ⚠ BREAKING CHANGES

* **build:** a vehicle declares several components of one role ([#426](https://github.com/breuerpeter/nexus/issues/426))

### Features

* **build:** a vehicle declares several components of one role ([#426](https://github.com/breuerpeter/nexus/issues/426)) ([eefb073](https://github.com/breuerpeter/nexus/commit/eefb073b500bccd72bf6dd62f79bd9fc6c43c5f4))


### Bug Fixes

* **px4:** a run builds and flies PX4 main and keeps its flight log ([#441](https://github.com/breuerpeter/nexus/issues/441)) ([0f862f9](https://github.com/breuerpeter/nexus/commit/0f862f9aa2fecf3c859d4b63ec636256b420d353))

## [0.11.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.10.0...nexus-uav-v0.11.0) (2026-11-23)


### Features

* **actuators:** a joint motor turns a commanded current into torque ([#425](https://github.com/breuerpeter/nexus/issues/425)) ([8709712](https://github.com/breuerpeter/nexus/commit/8709712aa017c8219885f2007f96ef4b412f379c))
* **build:** a peer gets its inputs' writer names when it is made ([#435](https://github.com/breuerpeter/nexus/issues/435)) ([95a1a85](https://github.com/breuerpeter/nexus/commit/95a1a8538b3b43eb088a98bad44f2e9bd8433ada))

## [0.10.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.9.0...nexus-uav-v0.10.0) (2026-11-10)


### Features

* **config:** a catalog package supplies its s3 credentials at the fetch ([#409](https://github.com/breuerpeter/nexus/issues/409)) ([460b168](https://github.com/breuerpeter/nexus/commit/460b1685f954a9e0b956ab30c6e4b30a7d707fea))

## [0.9.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.8.1...nexus-uav-v0.9.0) (2026-11-05)


### Features

* **core:** every cache path nexus keeps moves with NEXUS_CACHE_DIR ([#401](https://github.com/breuerpeter/nexus/issues/401)) ([833c034](https://github.com/breuerpeter/nexus/commit/833c0346e2047b6369ac518f6585ffc9ab0acb8e)), closes [#400](https://github.com/breuerpeter/nexus/issues/400)

## [0.8.1](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.8.0...nexus-uav-v0.8.1) (2026-11-04)


### Bug Fixes

* **peers:** PX4 SITL leaves no root-owned .post file in the tree ([#395](https://github.com/breuerpeter/nexus/issues/395)) ([6b0d2fc](https://github.com/breuerpeter/nexus/commit/6b0d2fcad76ce92c9c7df22e5f399596fe6725d2))
* **vehicle:** the rotors stand still until PX4 arms ([#399](https://github.com/breuerpeter/nexus/issues/399)) ([5a6b587](https://github.com/breuerpeter/nexus/commit/5a6b5872c287a4c4adebc52f908922ee92932856))

## [0.8.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.7.0...nexus-uav-v0.8.0) (2026-11-04)


### Features

* **px4:** PX4's flight log joins the recording at teardown ([#394](https://github.com/breuerpeter/nexus/issues/394)) ([ddf8b69](https://github.com/breuerpeter/nexus/commit/ddf8b69d01d042d78053808ae5bec00eaa4f4dd4))


### Bug Fixes

* **assets:** astro_max_base weighs the Astro Max's 5593 g ([#397](https://github.com/breuerpeter/nexus/issues/397)) ([be15a07](https://github.com/breuerpeter/nexus/commit/be15a07c6f4db36142d473eac0d5245edb872052))

## [0.7.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.6.1...nexus-uav-v0.7.0) (2026-11-03)


### Features

* **core:** a component reads only its own schema's attributes ([#388](https://github.com/breuerpeter/nexus/issues/388)) ([413e9a3](https://github.com/breuerpeter/nexus/commit/413e9a3a9127da700fcd7e206b235b63b55fe17b)), closes [#381](https://github.com/breuerpeter/nexus/issues/381)
* **rtx:** the RTX sensors render in process over ovrtx ([#367](https://github.com/breuerpeter/nexus/issues/367)) ([557af01](https://github.com/breuerpeter/nexus/commit/557af0162a566237ee5b107b89104baa9dc810c4)), closes [#361](https://github.com/breuerpeter/nexus/issues/361)
* **vehicle:** the ESC emits a terminal voltage and the motor is a nexus component over Newton's actuator ([#391](https://github.com/breuerpeter/nexus/issues/391)) ([093af12](https://github.com/breuerpeter/nexus/commit/093af129207ae2fb82beb74138370e2a6a953e78)), closes [#386](https://github.com/breuerpeter/nexus/issues/386)


### Bug Fixes

* **sensors:** the IMU saturates at its range, and PX4 sees it clipped ([#373](https://github.com/breuerpeter/nexus/issues/373)) ([4a0aef8](https://github.com/breuerpeter/nexus/commit/4a0aef8790689dce5cf7a31004b168d4bd3d4736)), closes [#370](https://github.com/breuerpeter/nexus/issues/370)

## [0.6.1](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.6.0...nexus-uav-v0.6.1) (2026-10-21)


### Bug Fixes

* **peers:** a run keeps PX4's store across a restart unless asked to start clean ([#355](https://github.com/breuerpeter/nexus/issues/355)) ([9463732](https://github.com/breuerpeter/nexus/commit/9463732db422b6c26f07e5d90f463ba723bd5acc)), closes [#354](https://github.com/breuerpeter/nexus/issues/354)

## [0.6.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.5.0...nexus-uav-v0.6.0) (2026-10-20)


### Features

* **ci:** a labelled PR touching a peer's folder flies that peer real ([#337](https://github.com/breuerpeter/nexus/issues/337)) ([b9d4eea](https://github.com/breuerpeter/nexus/commit/b9d4eeabe952915a184ff9673c3c618af3490ba2)), closes [#162](https://github.com/breuerpeter/nexus/issues/162)
* **config:** a catalog vehicle entry composes a base vehicle and its layers ([#346](https://github.com/breuerpeter/nexus/issues/346)) ([877eae2](https://github.com/breuerpeter/nexus/commit/877eae20c1d7bf60e3055492d31f36e17f1000a9)), closes [#331](https://github.com/breuerpeter/nexus/issues/331)
* **peers:** a declared peer's link reads the signals it names ([#347](https://github.com/breuerpeter/nexus/issues/347)) ([03f82ae](https://github.com/breuerpeter/nexus/commit/03f82ae7e1166db455533214893e5c7b556e2e7f)), closes [#341](https://github.com/breuerpeter/nexus/issues/341)
* **peers:** the run joins a declared peer and PX4 SITL over a serial link it owns ([#345](https://github.com/breuerpeter/nexus/issues/345)) ([60949e1](https://github.com/breuerpeter/nexus/commit/60949e11b12445280360f2bae5156d7a5dcdfd85)), closes [#342](https://github.com/breuerpeter/nexus/issues/342)
* **vehicle:** each rotor flies its own propeller values, not one shared set ([#348](https://github.com/breuerpeter/nexus/issues/348)) ([f92a746](https://github.com/breuerpeter/nexus/commit/f92a746567262db3fadd17c9d929e04198868e82)), closes [#185](https://github.com/breuerpeter/nexus/issues/185)


### Bug Fixes

* **peers:** a package's pin file for a peer it registers breaks no run ([#352](https://github.com/breuerpeter/nexus/issues/352)) ([a35b24a](https://github.com/breuerpeter/nexus/commit/a35b24a5a193d2058b86b06a7e79f0c430cfeaa5)), closes [#316](https://github.com/breuerpeter/nexus/issues/316)

## [0.5.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.4.0...nexus-uav-v0.5.0) (2026-10-19)


### ⚠ BREAKING CHANGES

* **peers:** a run's folder holds `px4_sitl/console.log` and `px4_sitl/<date>/<time>.ulg` in place of `px4.log` and `ulog/`, and `kit/console.log` in place of `kit.log`.

### Features

* **peers:** a peer states how it keeps time, and a run that can't keep it fails first ([#336](https://github.com/breuerpeter/nexus/issues/336)) ([317ebfb](https://github.com/breuerpeter/nexus/commit/317ebfb8da8af7e42d79853618cdcf1ebbd8e654)), closes [#325](https://github.com/breuerpeter/nexus/issues/325)
* **peers:** a project's container peer subclasses the public container peer ([#333](https://github.com/breuerpeter/nexus/issues/333)) ([9cab39e](https://github.com/breuerpeter/nexus/commit/9cab39e8a6b1d09b3551a5015d9bdb50d156cadd)), closes [#306](https://github.com/breuerpeter/nexus/issues/306)


### Bug Fixes

* **px4:** a run boots PX4 with no state an earlier run left ([#328](https://github.com/breuerpeter/nexus/issues/328)) ([b5f43e5](https://github.com/breuerpeter/nexus/commit/b5f43e5ba2d24823a7aea4d676eed99c893b8562)), closes [#327](https://github.com/breuerpeter/nexus/issues/327)

## [0.4.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.3.0...nexus-uav-v0.4.0) (2026-10-15)


### ⚠ BREAKING CHANGES

* NewtonPhysics takes no step_actuators, and the examples library drops Rotors and rigid_body_wrench_batched. The nexus-rl GoTo env still imports the latter until it moves to the articulated plant.
* **core:** a run with no verdict raises the public RunError ([#324](https://github.com/breuerpeter/nexus/issues/324))
* **build:** NexusPx4API is retired for NexusPx4API_1, which authors no airframe; nexus:airframe is an attribute of NexusPx4SitlAPI, declared on a Scope of its own, and a layer drops the peer by deactivating that Scope. build_from_launch takes no peers mapping, the receipt's px4 field is gone, Px4MavlinkController takes the run's instance in place of port and target_system, and KitPeer takes its pin in place of an image.

### Features

* **api:** a run writes its files to the folder the caller names ([#323](https://github.com/breuerpeter/nexus/issues/323)) ([2a6617b](https://github.com/breuerpeter/nexus/commit/2a6617bec24d528640ed25d224bbe410dc554691)), closes [#320](https://github.com/breuerpeter/nexus/issues/320)
* **assets:** s3:// assets come through boto3 under nexus-uav[s3] ([#326](https://github.com/breuerpeter/nexus/issues/326)) ([a4d9d62](https://github.com/breuerpeter/nexus/commit/a4d9d625030de5945d32e4554b5599620b946d5c)), closes [#322](https://github.com/breuerpeter/nexus/issues/322)
* **build:** every role and peer builds from the vehicle's USD ([#315](https://github.com/breuerpeter/nexus/issues/315)) ([46764ac](https://github.com/breuerpeter/nexus/commit/46764acaaf9f8c49c1673b640cc496f77833e643)), closes [#261](https://github.com/breuerpeter/nexus/issues/261)
* **core:** a run with no verdict raises the public RunError ([#324](https://github.com/breuerpeter/nexus/issues/324)) ([2c2c1d9](https://github.com/breuerpeter/nexus/commit/2c2c1d9913cf85571a10aa104f15d246523d7067)), closes [#321](https://github.com/breuerpeter/nexus/issues/321)
* every controller flies one plant on the vehicle's Newton motors ([#319](https://github.com/breuerpeter/nexus/issues/319)) ([1c6afe6](https://github.com/breuerpeter/nexus/commit/1c6afe6c145987072e09fcf9db3af4ed689957c8))

## [0.3.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.2.0...nexus-uav-v0.3.0) (2026-10-13)


### ⚠ BREAKING CHANGES

* **catalog:** an installed package adds a catalog layer and its pin files ([#313](https://github.com/breuerpeter/nexus/issues/313))

### Features

* **catalog:** an installed package adds a catalog layer and its pin files ([#313](https://github.com/breuerpeter/nexus/issues/313)) ([cf422f4](https://github.com/breuerpeter/nexus/commit/cf422f469b7f6e24466306f6af16176d6a64b280)), closes [#305](https://github.com/breuerpeter/nexus/issues/305)

## [0.2.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.1.0...nexus-uav-v0.2.0) (2026-10-13)


### ⚠ BREAKING CHANGES

* **peers:** PX4_DIR goes; set NEXUS_PX4_SITL_REF to a checkout's absolute path instead. A project's nexus.px4.ref becomes nexus.px4_sitl.ref, and the old name now fails the run.

### Features

* **peers:** every peer resolves its pin the same way ([#309](https://github.com/breuerpeter/nexus/issues/309)) ([3b2b879](https://github.com/breuerpeter/nexus/commit/3b2b8794751b834f6272807f6b68da5a011bc586)), closes [#304](https://github.com/breuerpeter/nexus/issues/304)


### Bug Fixes

* **loop:** a run whose PX4 never starts lockstep fails ([#308](https://github.com/breuerpeter/nexus/issues/308)) ([b6e5b57](https://github.com/breuerpeter/nexus/commit/b6e5b57ed536adb588ac6846c58b70acfef389ff)), closes [#129](https://github.com/breuerpeter/nexus/issues/129)
* **px4:** a run's artifacts name the ULog PX4 wrote for that run ([#310](https://github.com/breuerpeter/nexus/issues/310)) ([dc13009](https://github.com/breuerpeter/nexus/commit/dc13009b5e30c5ec686ffcf4d68bf063ddefb7dd)), closes [#145](https://github.com/breuerpeter/nexus/issues/145)

## [0.1.0](https://github.com/breuerpeter/nexus/compare/nexus-uav-v0.1.0...nexus-uav-v0.1.0) (2026-10-12)


### ⚠ BREAKING CHANGES

* the import package is nexus_uav and the distribution nexus-uav.
* **sensors:** every sensor decimates by one due-time rule ([#294](https://github.com/breuerpeter/nexus/issues/294))
* **api:** History.latest() is gone, and Signal.read gives a struct instance or an array without the leading axis.
* **sensors:** Component.connect takes the links of the peers the class requires; SensorRun, Site and the scene's origin reader are gone, and a sensor's class takes the model and its site.
* **scene:** --geo, Sim(geo=), LaunchConfig.set_geodetic_origin and the catalog's and receipt's geodetic_origin are gone, and a catalog scene names its USD file. An override layer moves a scene's origin.
* **recording:** Sim and Sim.from_orchestrator take no observe argument.
* **sensors:** Px4MavlinkController takes no gps_rate_hz; the GPS receiver's nexus:rate sets how often HIL_GPS goes out.
* nexus_sim.Measurement is gone, and a controller's exchange takes (t, timeout).
* a component schema that includes no role schema, or two, fails the build. A project's own schema includes one, such as NexusSensorRoleAPI.
* a vehicle declares NexusPx4API and NexusPx4SitlAPI on a Scope under its root prim, named Controller by convention; a vehicle that declares them on its root prim fails the build.
* Measurement has no state field; an estimator's estimate signal carries the vehicle's state.
* each concept has one word, defined once on a Concepts page ([#251](https://github.com/breuerpeter/nexus/issues/251))
* Sim.controller is gone; a flight reads a component it built from the object it holds.
* the hand-run ground stack and --stream go ([#242](https://github.com/breuerpeter/nexus/issues/242))
* **packaging:** import nexus_sim, not nexus.
* **guidance:** Sim and Sim.from_orchestrator take no reached_m, final_hold_s or operator; a flight passes guidance= and reads sim.guidance.
* **px4:** a script opens OffboardClient on the run's port map ([#204](https://github.com/breuerpeter/nexus/issues/204))
* **actuators:** the actuator seam splits into a command seam and a force seam ([#205](https://github.com/breuerpeter/nexus/issues/205))
* **config:** LaunchConfig loses six fields, and runtime.device rejects a device ordinal such as cuda:0.
* **actuators:** a vehicle USD declares each rotor's propeller with NexusPropellerAPI on the rotor's rigid body. A vehicle that authors propeller:* attributes on its rotor joints no longer builds.
* **build:** --px4, --px4-instance, Sim(px4=, px4_instance=), LaunchConfig.peers, Peers and Px4Peer are gone. A vehicle declares its PX4 SITL peer with NexusPx4SitlAPI, and a layer drops it to fly an external autopilot.
* **config:** a catalog with a defaults block no longer loads, and Sim and nexus run require a vehicle and a scene.
* **core:** Sim(control=), --control, LaunchConfig.control and set_control, and the catalog's px4 field are gone. A vehicle declares its controller in its USD.
* **core:** nexus.EnvSample is no longer exported.
* **cli:** --runtime leaves the command-line tool, LaunchConfig's runtime.backend and the empty isaacsim extra go, the isaacsim compose service and its image go, and nexus script runs only Kit-only asset scripts in the Kit image, with no nexus code inside.
* **config:** ship two Astro Max vehicles in the catalog ([#4](https://github.com/breuerpeter/nexus/issues/4))

### Features

* a component with no geometry sits on a scope prim of its own ([#259](https://github.com/breuerpeter/nexus/issues/259)) ([1cbc90f](https://github.com/breuerpeter/nexus/commit/1cbc90f0b84c2485f2fc0cab01d9ffa53897110a)), closes [#258](https://github.com/breuerpeter/nexus/issues/258)
* **actuators:** each rotor declares its propeller on its rigid body ([#166](https://github.com/breuerpeter/nexus/issues/166)) ([2668f83](https://github.com/breuerpeter/nexus/commit/2668f835f59b2e8493536537ec538568b4a9fca0)), closes [#32](https://github.com/breuerpeter/nexus/issues/32)
* **actuators:** the actuator seam splits into a command seam and a force seam ([#205](https://github.com/breuerpeter/nexus/issues/205)) ([1c9fb2c](https://github.com/breuerpeter/nexus/commit/1c9fb2c876b5bc24e43bff1065407ad5f35a6d57)), closes [#169](https://github.com/breuerpeter/nexus/issues/169)
* **api:** a script reads a signal's live value by its path, and the sim time ([#287](https://github.com/breuerpeter/nexus/issues/287)) ([8d3e5e4](https://github.com/breuerpeter/nexus/commit/8d3e5e4e54752cfad106c9d939bd93d7fe99b3af)), closes [#280](https://github.com/breuerpeter/nexus/issues/280)
* **api:** export the component, registry and peer contracts ([#277](https://github.com/breuerpeter/nexus/issues/277)) ([2ce4b9b](https://github.com/breuerpeter/nexus/commit/2ce4b9bdc96237df47b9e6f6150a1c05f0e4e678)), closes [#44](https://github.com/breuerpeter/nexus/issues/44)
* **api:** the RL project imports only the public surface ([#279](https://github.com/breuerpeter/nexus/issues/279)) ([80d4036](https://github.com/breuerpeter/nexus/commit/80d4036da40a84de8b196cf2f5b257383138c491)), closes [#53](https://github.com/breuerpeter/nexus/issues/53)
* **assets:** a photoreal catalog scene with static geometry ([#153](https://github.com/breuerpeter/nexus/issues/153)) ([cda6cc7](https://github.com/breuerpeter/nexus/commit/cda6cc7533da1485c94217fc64634509015e3574)), closes [#101](https://github.com/breuerpeter/nexus/issues/101)
* **build:** a run composes an override layer, and the peer flags go ([#160](https://github.com/breuerpeter/nexus/issues/160)) ([b0e586a](https://github.com/breuerpeter/nexus/commit/b0e586adcaded90f66339295f5ab371d511e3a1c)), closes [#156](https://github.com/breuerpeter/nexus/issues/156)
* components declare typed signals, and the builder wires them once ([#249](https://github.com/breuerpeter/nexus/issues/249)) ([eafeb68](https://github.com/breuerpeter/nexus/commit/eafeb686a1cbb3872e76acd5044e85941b304112)), closes [#241](https://github.com/breuerpeter/nexus/issues/241)
* **config:** a project catalog extends the bundled one ([#17](https://github.com/breuerpeter/nexus/issues/17)) ([b520f74](https://github.com/breuerpeter/nexus/commit/b520f7406e2f715e7f8bfce6ce3959fc2aa0a2d4))
* **config:** a run names its vehicle and scene, and the catalog's defaults go ([#154](https://github.com/breuerpeter/nexus/issues/154)) ([e3fc6f0](https://github.com/breuerpeter/nexus/commit/e3fc6f024b7fb9963ee3ea0d7b90c9264c439c3e)), closes [#34](https://github.com/breuerpeter/nexus/issues/34)
* **config:** ship two Astro Max vehicles in the catalog ([#4](https://github.com/breuerpeter/nexus/issues/4)) ([32e1b2f](https://github.com/breuerpeter/nexus/commit/32e1b2f93aa9c2cbcf09ef7c2edd72f7399a0cab)), closes [#3](https://github.com/breuerpeter/nexus/issues/3)
* **core:** scene ambient values resolve at build, and the Environment seam goes ([#117](https://github.com/breuerpeter/nexus/issues/117)) ([087085c](https://github.com/breuerpeter/nexus/commit/087085cf941e89746cb58f6fc68b26e89046ae88)), closes [#38](https://github.com/breuerpeter/nexus/issues/38)
* **core:** the loop runs each component's work as device and host stages ([#120](https://github.com/breuerpeter/nexus/issues/120)) ([5180cd5](https://github.com/breuerpeter/nexus/commit/5180cd5835142408b83c01d05271f717c10f7e47)), closes [#39](https://github.com/breuerpeter/nexus/issues/39)
* **core:** the vehicle USD declares its controller, and --control goes ([#151](https://github.com/breuerpeter/nexus/issues/151)) ([4faa4d1](https://github.com/breuerpeter/nexus/commit/4faa4d1e9313a82291676148c709c84b2c3a21fa)), closes [#33](https://github.com/breuerpeter/nexus/issues/33)
* **docs:** the Benchmarking page plots each gated metric over the commits ([#201](https://github.com/breuerpeter/nexus/issues/201)) ([1ded2b9](https://github.com/breuerpeter/nexus/commit/1ded2b932218ee5ed59895c6b53a21fa8822e272)), closes [#81](https://github.com/breuerpeter/nexus/issues/81)
* each component's schema states its role ([#260](https://github.com/breuerpeter/nexus/issues/260)) ([cb4fa3e](https://github.com/breuerpeter/nexus/commit/cb4fa3e7acac472d2552bad5780083fdcf62a38d)), closes [#257](https://github.com/breuerpeter/nexus/issues/257)
* each sensor's output is a signal of its own type, cameras included ([#256](https://github.com/breuerpeter/nexus/issues/256)) ([10430fb](https://github.com/breuerpeter/nexus/commit/10430fb2807af51997c5efb3e22fb41ce9140ec8)), closes [#149](https://github.com/breuerpeter/nexus/issues/149)
* guidance and control read an estimator's estimate ([#252](https://github.com/breuerpeter/nexus/issues/252)) ([b4443f7](https://github.com/breuerpeter/nexus/commit/b4443f7879ddeb47a6e10a0273572ef9a28e6d7c)), closes [#228](https://github.com/breuerpeter/nexus/issues/228)
* **guidance:** guidance is a loop seam, the Operator protocol goes ([#203](https://github.com/breuerpeter/nexus/issues/203)) ([d825885](https://github.com/breuerpeter/nexus/commit/d8258856c013d4b786f6b614bf119e45762ef175)), closes [#210](https://github.com/breuerpeter/nexus/issues/210)
* **logging:** an entity path names its process, component and instance ([#193](https://github.com/breuerpeter/nexus/issues/193)) ([4d59000](https://github.com/breuerpeter/nexus/commit/4d59000182ef8a7dec9d6b98a0506b70af11290f)), closes [#47](https://github.com/breuerpeter/nexus/issues/47)
* **loop:** each tick has one exact sim time, and its rows describe it ([#290](https://github.com/breuerpeter/nexus/issues/290)) ([5122ce1](https://github.com/breuerpeter/nexus/commit/5122ce12b00f33a0eaca353e8045839377120184)), closes [#229](https://github.com/breuerpeter/nexus/issues/229)
* **peers:** every peer ships a fake that speaks its link ([#155](https://github.com/breuerpeter/nexus/issues/155)) ([0125759](https://github.com/breuerpeter/nexus/commit/0125759a3449a7619d748b28b068fe7d75121bdc)), closes [#113](https://github.com/breuerpeter/nexus/issues/113)
* **px4:** a script opens OffboardClient on the run's port map ([#204](https://github.com/breuerpeter/nexus/issues/204)) ([f2ff238](https://github.com/breuerpeter/nexus/commit/f2ff238cbc0d891b7b3b1e3feb74cdb380ae1676)), closes [#194](https://github.com/breuerpeter/nexus/issues/194)
* **px4:** PX4 is a peer the run starts, built from its controller's pin ([#119](https://github.com/breuerpeter/nexus/issues/119)) ([618fb70](https://github.com/breuerpeter/nexus/commit/618fb70ad9c004dba785cc01caba08ed08e8ced5)), closes [#37](https://github.com/breuerpeter/nexus/issues/37)
* **recording:** the plant writes signals, and every history reads as records ([#282](https://github.com/breuerpeter/nexus/issues/282)) ([149be06](https://github.com/breuerpeter/nexus/commit/149be06213bce601d3ec2137da3e5b12ddd6d048)), closes [#275](https://github.com/breuerpeter/nexus/issues/275)
* **recording:** the Recorder keeps each signal's history, and no component records itself ([#273](https://github.com/breuerpeter/nexus/issues/273)) ([fd098f7](https://github.com/breuerpeter/nexus/commit/fd098f7b47f616e8bc6ff8f596b940826be2e4ae)), closes [#250](https://github.com/breuerpeter/nexus/issues/250)
* **recording:** the recording holds every row, written from the Recorder's histories ([#264](https://github.com/breuerpeter/nexus/issues/264)) ([722ff3b](https://github.com/breuerpeter/nexus/commit/722ff3b07fb16030109ef2299a1f5136ac70d046)), closes [#111](https://github.com/breuerpeter/nexus/issues/111)
* **rendering:** the Kit peer runs NVIDIA's image as pulled ([#126](https://github.com/breuerpeter/nexus/issues/126)) ([32ebe1c](https://github.com/breuerpeter/nexus/commit/32ebe1cb462254877c96b0327f91a10bc9de5fb2)), closes [#124](https://github.com/breuerpeter/nexus/issues/124)
* **scene:** a scene's PhysicsScene prim holds its geodetic origin ([#284](https://github.com/breuerpeter/nexus/issues/284)) ([9dca7ac](https://github.com/breuerpeter/nexus/commit/9dca7ac962db63b2c6885a33a7dc89713278deb6)), closes [#281](https://github.com/breuerpeter/nexus/issues/281)
* **sensors:** a sensor's prim is a Newton site, and SensorRun goes ([#283](https://github.com/breuerpeter/nexus/issues/283)) ([35b16ff](https://github.com/breuerpeter/nexus/commit/35b16ff079288e2171519c3f095a8ab9c6b8a8ba)), closes [#278](https://github.com/breuerpeter/nexus/issues/278)
* **sensors:** sensors are declared by API schemas in the vehicle USD ([#180](https://github.com/breuerpeter/nexus/issues/180)) ([1eed48b](https://github.com/breuerpeter/nexus/commit/1eed48b852b83fcface35eea18e6046e8a159581)), closes [#9](https://github.com/breuerpeter/nexus/issues/9)
* **sensors:** the IMU honours its prim's full transform on any body ([#212](https://github.com/breuerpeter/nexus/issues/212)) ([c7bf2bd](https://github.com/breuerpeter/nexus/commit/c7bf2bda8698b9e3b0101ff3192de7b3ecffe821)), closes [#52](https://github.com/breuerpeter/nexus/issues/52)
* **sensors:** the in-graph sensors sample at their declared rates ([#223](https://github.com/breuerpeter/nexus/issues/223)) ([9d74670](https://github.com/breuerpeter/nexus/commit/9d746704316fd3e6cdc12de14646eb6ae28b098a)), closes [#51](https://github.com/breuerpeter/nexus/issues/51)
* the hand-run ground stack and --stream go ([#242](https://github.com/breuerpeter/nexus/issues/242)) ([26c6b61](https://github.com/breuerpeter/nexus/commit/26c6b617f112b95c6e579b72389e5366e85990a6)), closes [#42](https://github.com/breuerpeter/nexus/issues/42)
* **usd:** a schema plugin and an open registry for components ([#140](https://github.com/breuerpeter/nexus/issues/140)) ([8d6d494](https://github.com/breuerpeter/nexus/commit/8d6d4940aac32f5b70b2ae548c87b7487599fb92)), closes [#31](https://github.com/breuerpeter/nexus/issues/31)
* **usd:** schemas evolve by version, and the build fails an unknown one ([#176](https://github.com/breuerpeter/nexus/issues/176)) ([c79c3f2](https://github.com/breuerpeter/nexus/commit/c79c3f2e7e0b947b6d37fff02b7745a45ef6fb59)), closes [#114](https://github.com/breuerpeter/nexus/issues/114)


### Bug Fixes

* **assets:** a scene re-root keeps material bindings and shader links ([#128](https://github.com/breuerpeter/nexus/issues/128)) ([1f238f1](https://github.com/breuerpeter/nexus/commit/1f238f160c13779e77505a415a86e819a6310358)), closes [#65](https://github.com/breuerpeter/nexus/issues/65)
* **ci:** a runner cancelled mid-start no longer outlives its run ([#136](https://github.com/breuerpeter/nexus/issues/136)) ([a2b0d9b](https://github.com/breuerpeter/nexus/commit/a2b0d9b5c88bb73bae7be776cf54935b7bfa2a34)), closes [#78](https://github.com/breuerpeter/nexus/issues/78)
* **ci:** an upload run holds back a red flight's docs recording ([#197](https://github.com/breuerpeter/nexus/issues/197)) ([2e439e4](https://github.com/breuerpeter/nexus/commit/2e439e4af60532ad663231c8bb0ce611d9efe93f)), closes [#95](https://github.com/breuerpeter/nexus/issues/95)
* **ci:** gate the rl leg by the kind of quantity each check reads ([#68](https://github.com/breuerpeter/nexus/issues/68)) ([ab8dc8a](https://github.com/breuerpeter/nexus/commit/ab8dc8a42544f29c63ab5f9e5615cdbc73510449)), closes [#15](https://github.com/breuerpeter/nexus/issues/15)
* **ci:** let an approved fork run check out the fork's code ([#24](https://github.com/breuerpeter/nexus/issues/24)) ([7ab3a28](https://github.com/breuerpeter/nexus/commit/7ab3a2810ea317d87ddf729cac5173ae456a53f3))
* **ci:** lint reds a pull request that stales nexus-rl/uv.lock ([#207](https://github.com/breuerpeter/nexus/issues/207)) ([a984b80](https://github.com/breuerpeter/nexus/commit/a984b80b32eaae098c55fecd24107ad70ac43d08)), closes [#202](https://github.com/breuerpeter/nexus/issues/202)
* **ci:** the bench feed reads under a ListBucket grant, and the runner says so ([#138](https://github.com/breuerpeter/nexus/issues/138)) ([80bc50c](https://github.com/breuerpeter/nexus/commit/80bc50cdd1e9e724e4d1c7a962765646dd429005)), closes [#116](https://github.com/breuerpeter/nexus/issues/116)
* **ci:** the release pull request keeps both locks fresh ([#183](https://github.com/breuerpeter/nexus/issues/183)) ([f63336b](https://github.com/breuerpeter/nexus/commit/f63336b788d0f380879a5fa70d18887f424a1aa4))
* **cli:** launch the Kit container from an installed package ([#22](https://github.com/breuerpeter/nexus/issues/22)) ([821a007](https://github.com/breuerpeter/nexus/commit/821a0073bd096671066e3311de3054b19cf09cbe)), closes [#12](https://github.com/breuerpeter/nexus/issues/12)
* **config:** the receipt records only what a run applies ([#184](https://github.com/breuerpeter/nexus/issues/184)) ([02ea594](https://github.com/breuerpeter/nexus/commit/02ea594178134f14285c61f2502af9ee232e0e57)), closes [#173](https://github.com/breuerpeter/nexus/issues/173)
* **docs:** the docs and the config name only what the tree holds ([#225](https://github.com/breuerpeter/nexus/issues/225)) ([2f6c819](https://github.com/breuerpeter/nexus/commit/2f6c8193021e821dafd7c0b23aff468c2d95b004)), closes [#220](https://github.com/breuerpeter/nexus/issues/220)
* **examples:** goto_policy fetches its hosted policy from the catalog base ([#67](https://github.com/breuerpeter/nexus/issues/67)) ([1445f6a](https://github.com/breuerpeter/nexus/commit/1445f6a460123da7bde2ef1f75f31324e2818819)), closes [#66](https://github.com/breuerpeter/nexus/issues/66)
* **examples:** the acados extra names only packages PyPI serves ([#192](https://github.com/breuerpeter/nexus/issues/192)) ([872045d](https://github.com/breuerpeter/nexus/commit/872045d17067f27d2fc586fee85c4bd915848248)), closes [#182](https://github.com/breuerpeter/nexus/issues/182)
* **examples:** the PX4 gate forgives a logger cap line for any topic ([#141](https://github.com/breuerpeter/nexus/issues/141)) ([3068275](https://github.com/breuerpeter/nexus/commit/3068275ace16eade79331dd6ca9708b23c6b9bf0)), closes [#137](https://github.com/breuerpeter/nexus/issues/137)
* **notices:** name every file a foreign header marks; goto_env is Apache-2.0 ([#227](https://github.com/breuerpeter/nexus/issues/227)) ([dc292cb](https://github.com/breuerpeter/nexus/commit/dc292cbce1d52be11291cd05ff7322db64b2bdc4)), closes [#219](https://github.com/breuerpeter/nexus/issues/219)
* **orchestrator:** capture the host-exchange graph before PX4 dials in ([#61](https://github.com/breuerpeter/nexus/issues/61)) ([94009bc](https://github.com/breuerpeter/nexus/commit/94009bc1ba3c738f720bf4e7dbec7b840eda0d88)), closes [#26](https://github.com/breuerpeter/nexus/issues/26)
* **packaging:** an installed nexus-sim pins the warp-lang CI flies ([#127](https://github.com/breuerpeter/nexus/issues/127)) ([cec9165](https://github.com/breuerpeter/nexus/commit/cec9165f74278d0880bba13230862a73e84d9f8f)), closes [#62](https://github.com/breuerpeter/nexus/issues/62)
* **packaging:** the wheel and sdist ship no CLAUDE.md ([#240](https://github.com/breuerpeter/nexus/issues/240)) ([7613209](https://github.com/breuerpeter/nexus/commit/7613209f8c8abf5a6c7e09035de530d84894fe56)), closes [#217](https://github.com/breuerpeter/nexus/issues/217)
* **px4:** a late PX4 dial-in logs no ekf2 missing data line ([#60](https://github.com/breuerpeter/nexus/issues/60)) ([cab8ef9](https://github.com/breuerpeter/nexus/commit/cab8ef92bd31469d5666679aa6417a3322b3ee69)), closes [#57](https://github.com/breuerpeter/nexus/issues/57)
* **px4:** allowlist the missing-parameter message, not [param] ([#23](https://github.com/breuerpeter/nexus/issues/23)) ([eb78bb9](https://github.com/breuerpeter/nexus/commit/eb78bb9a9e9f8a973a8a28c62b4e1d9caa2e6e74)), closes [#21](https://github.com/breuerpeter/nexus/issues/21)
* **sensors:** every sensor decimates by one due-time rule ([#294](https://github.com/breuerpeter/nexus/issues/294)) ([f964a1b](https://github.com/breuerpeter/nexus/commit/f964a1bca2f7934eb44cb8e6292c0437298acf0d)), closes [#263](https://github.com/breuerpeter/nexus/issues/263)


### Performance Improvements

* **tests:** fixture-vehicle tests share their builds, and the Kit fake stops at once ([#232](https://github.com/breuerpeter/nexus/issues/232)) ([9224844](https://github.com/breuerpeter/nexus/commit/9224844a53404da8245afbabec55f765edd3b92b)), closes [#209](https://github.com/breuerpeter/nexus/issues/209)


### Miscellaneous Chores

* **release:** the first release is 0.1.0 and its README links resolve ([#295](https://github.com/breuerpeter/nexus/issues/295)) ([2049b5e](https://github.com/breuerpeter/nexus/commit/2049b5ecc4c3fa023429b41f1e22195bdfab4478)), closes [#55](https://github.com/breuerpeter/nexus/issues/55)


### Code Refactoring

* each concept has one word, defined once on a Concepts page ([#251](https://github.com/breuerpeter/nexus/issues/251)) ([6d50ebb](https://github.com/breuerpeter/nexus/commit/6d50ebb16841db08a151acb90d8dd2ecf3fb7c49)), closes [#247](https://github.com/breuerpeter/nexus/issues/247)
* **packaging:** the import package is nexus_sim, imported as nx ([#230](https://github.com/breuerpeter/nexus/issues/230)) ([c77617c](https://github.com/breuerpeter/nexus/commit/c77617c11c8e85f4231af561e8cb0e2d46fb2a94)), closes [#216](https://github.com/breuerpeter/nexus/issues/216)


### Build System

* publish as nexus-uav with the import package nexus_uav ([#297](https://github.com/breuerpeter/nexus/issues/297)) ([0972f33](https://github.com/breuerpeter/nexus/commit/0972f332f0bb335ce0e3ed5e574874a889b8ad89)), closes [#296](https://github.com/breuerpeter/nexus/issues/296)

## Changelog

All notable changes to the project are documented here. This file is maintained automatically by [release-please](https://github.com/googleapis/release-please) from [Conventional Commit](https://www.conventionalcommits.org/) messages on `main`; release entries are prepended below as versions are tagged.
