import pytest

from lsk_common.auth import Principal
from lsk_common.security import PolicyError, validate_job_spec
from lsk_common.states import JobState, PromotionStage, Role


def test_job_states_are_explicit():
    assert {s.value for s in JobState} == {
        "pending",
        "running",
        "successful",
        "failed",
        "cancelled",
        "timed_out",
    }


def test_promotion_stages():
    assert PromotionStage.APPROVED.value == "approved"


def test_rbac_rank():
    developer = Principal("developer", Role.DEVELOPER, "risk")
    assert developer.has_at_least(Role.VIEWER)
    assert not developer.has_at_least(Role.APPROVER)


def test_job_spec_rejects_privilege_escalation():
    with pytest.raises(PolicyError, match="forbidden"):
        validate_job_spec(
            {"entrypoint": "workloads.training.ray_tabular_train", "privileged": True},
            allow_gpu=False,
            max_cpu=4,
            max_memory_gb=8,
            max_gpus=0,
        )


def test_job_spec_rejects_unapproved_entrypoint():
    with pytest.raises(PolicyError):
        validate_job_spec(
            {"entrypoint": "os.system"},
            allow_gpu=False,
            max_cpu=4,
            max_memory_gb=8,
            max_gpus=0,
        )


def test_job_spec_rejects_gpu_when_disabled():
    with pytest.raises(PolicyError, match="GPU"):
        validate_job_spec(
            {"resources": {"cpu": 1, "memory_gb": 1, "gpus": 1}},
            allow_gpu=False,
            max_cpu=4,
            max_memory_gb=8,
            max_gpus=0,
        )
