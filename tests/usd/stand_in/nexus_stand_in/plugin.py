"""Stand-in NexusPlugin manifest for component and schema discovery tests."""

from nexus_uav import NexusPlugin

PLUGIN = NexusPlugin(
    name="nexus_stand_in",
    components={
        "StandInAPI": "nexus_stand_in.heavy:StandIn",
        "StandInSensorAPI": "nexus_stand_in.sensor:StandInSensor",
        "StandInEstimatorAPI": "nexus_stand_in.estimator:StandInEstimator",
    },
)
