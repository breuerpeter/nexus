"""Runner placement discovery pairs default-VPC subnets with tagged security groups when an opt-in tag names a key,
failing closed instead of trying the default security group.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "discover_aws_runner_config.py"
_SPEC = importlib.util.spec_from_file_location("discover_aws_runner_config", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

_EGRESS = [{"IpProtocol": "-1", "IpRanges": [{"CidrIp": "0.0.0.0/0"}]}]


def _fake_aws(*, tagged_sgs: list[dict], default_sgs: list[dict]):
    """Build a stub EC2 caller with one offered AZ, one default VPC, and two default subnets."""
    calls: list[tuple[str, ...]] = []

    def call(region: str, *args: str):
        calls.append((region, *args))
        cmd = args[0]
        if cmd == "describe-instance-type-offerings":
            return ["usw2-az1", "usw2-az2"]
        if cmd == "describe-images":
            return ["ami-123"]
        if cmd == "describe-subnets":
            if any("Name=tag:" in a for a in args):
                return []
            return [
                {
                    "SubnetId": "subnet-a",
                    "VpcId": "vpc-1",
                    "AvailabilityZoneId": "usw2-az1",
                    "AvailabilityZone": "us-west-2a",
                },
                {
                    "SubnetId": "subnet-b",
                    "VpcId": "vpc-1",
                    "AvailabilityZoneId": "usw2-az2",
                    "AvailabilityZone": "us-west-2b",
                },
            ]
        if cmd == "describe-security-groups":
            if any("Name=tag:" in a for a in args):
                return tagged_sgs
            return default_sgs
        if cmd == "describe-vpcs":
            return ["vpc-1"]
        raise AssertionError(f"unexpected aws ec2 call: {args}")

    return call, calls


def test_tagged_security_group_pairs_with_default_vpc_subnets_without_querying_default_sg():
    """When `tag_key` names a key and the default VPC has a tagged egress SG, discovery pairs it with default subnets."""
    aws_call, calls = _fake_aws(
        tagged_sgs=[{"GroupId": "sg-tagged", "VpcId": "vpc-1", "IpPermissionsEgress": _EGRESS}],
        default_sgs=[{"GroupId": "sg-default", "VpcId": "vpc-1", "IpPermissionsEgress": _EGRESS}],
    )
    warnings: list[str] = []

    candidates = _MOD.discover_candidates(
        ["us-west-2"], "g5.2xlarge", "runner-opt-in", aws_call=aws_call, warn=warnings.append
    )

    assert candidates == [
        {"imageId": "ami-123", "subnetId": "subnet-a", "securityGroupId": "sg-tagged", "region": "us-west-2"},
        {"imageId": "ami-123", "subnetId": "subnet-b", "securityGroupId": "sg-tagged", "region": "us-west-2"},
    ]
    assert not warnings
    assert not any("Name=group-name,Values=default" in " ".join(c) for c in calls)


def test_tagged_mode_fails_closed_when_default_vpc_lacks_a_tagged_security_group():
    """When `tag_key` names a key and the default VPC has no tagged egress SG, discovery emits no default-SG fallback."""
    aws_call, _ = _fake_aws(
        tagged_sgs=[],
        default_sgs=[{"GroupId": "sg-default", "VpcId": "vpc-1", "IpPermissionsEgress": _EGRESS}],
    )
    warnings: list[str] = []

    candidates = _MOD.discover_candidates(
        ["us-west-2"], "g5.2xlarge", "runner-opt-in", aws_call=aws_call, warn=warnings.append
    )

    assert candidates == []
    assert any("runner-opt-in=true" in msg for msg in warnings)


def test_tagged_security_group_with_inbound_rules_is_skipped_for_zero_ingress_group():
    """Discovery skips tagged groups with inbound rules even when they sort ahead of a zero-ingress group."""
    aws_call, _ = _fake_aws(
        tagged_sgs=[
            {
                "GroupId": "sg-000-open-ssh",
                "VpcId": "vpc-1",
                "IpPermissions": [{"FromPort": 22, "ToPort": 22, "IpProtocol": "tcp"}],
                "IpPermissionsEgress": _EGRESS,
            },
            {
                "GroupId": "sg-zzz-zero-ingress",
                "VpcId": "vpc-1",
                "IpPermissions": [],
                "IpPermissionsEgress": _EGRESS,
            },
        ],
        default_sgs=[{"GroupId": "sg-default", "VpcId": "vpc-1", "IpPermissionsEgress": _EGRESS}],
    )
    warnings: list[str] = []

    candidates = _MOD.discover_candidates(
        ["us-west-2"], "g5.2xlarge", "runner-opt-in", aws_call=aws_call, warn=warnings.append
    )

    assert [c["securityGroupId"] for c in candidates] == ["sg-zzz-zero-ingress", "sg-zzz-zero-ingress"]
    assert any("sg-000-open-ssh" in msg for msg in warnings)


def test_tagged_security_group_requires_full_ipv4_internet_egress():
    """Discovery skips IPv6-only and single-port tagged groups in favor of one allowing all outbound IPv4 traffic."""
    aws_call, _ = _fake_aws(
        tagged_sgs=[
            {
                "GroupId": "sg-000-ipv6-only",
                "VpcId": "vpc-1",
                "IpPermissions": [],
                "IpPermissionsEgress": [{"IpProtocol": "-1", "Ipv6Ranges": [{"CidrIpv6": "::/0"}]}],
            },
            {
                "GroupId": "sg-001-https-only",
                "VpcId": "vpc-1",
                "IpPermissions": [],
                "IpPermissionsEgress": [
                    {"IpProtocol": "tcp", "FromPort": 443, "ToPort": 443, "IpRanges": [{"CidrIp": "0.0.0.0/0"}]}
                ],
            },
            {
                "GroupId": "sg-zzz-full-ipv4",
                "VpcId": "vpc-1",
                "IpPermissions": [],
                "IpPermissionsEgress": _EGRESS,
            },
        ],
        default_sgs=[{"GroupId": "sg-default", "VpcId": "vpc-1", "IpPermissionsEgress": _EGRESS}],
    )
    warnings: list[str] = []

    candidates = _MOD.discover_candidates(
        ["us-west-2"], "g5.2xlarge", "runner-opt-in", aws_call=aws_call, warn=warnings.append
    )

    assert [c["securityGroupId"] for c in candidates] == ["sg-zzz-full-ipv4", "sg-zzz-full-ipv4"]
    assert any("sg-000-ipv6-only" in msg for msg in warnings)
    assert any("sg-001-https-only" in msg for msg in warnings)


def test_untagged_mode_keeps_default_vpc_security_group_discovery():
    """When `tag_key` is empty, discovery uses the default VPC's egress-allowing default security group."""
    aws_call, _ = _fake_aws(
        tagged_sgs=[],
        default_sgs=[{"GroupId": "sg-default", "VpcId": "vpc-1", "IpPermissionsEgress": _EGRESS}],
    )
    warnings: list[str] = []

    candidates = _MOD.discover_candidates(["us-west-2"], "g5.2xlarge", "", aws_call=aws_call, warn=warnings.append)

    assert [c["securityGroupId"] for c in candidates] == ["sg-default", "sg-default"]
    assert not warnings
