"""Explicit lifecycle states for jobs, promotions, and deployments."""

from __future__ import annotations

from enum import Enum


class JobState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESSFUL = "successful"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


TERMINAL_JOB_STATES = {
    JobState.SUCCESSFUL,
    JobState.FAILED,
    JobState.CANCELLED,
    JobState.TIMED_OUT,
}


class PromotionStage(str, Enum):
    TRAINING = "training"
    REGISTERED = "registered"
    EVALUATED = "evaluated"
    APPROVED = "approved"
    STAGING = "staging"
    PRODUCTION = "production"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


PROMOTION_ORDER = [
    PromotionStage.TRAINING,
    PromotionStage.REGISTERED,
    PromotionStage.EVALUATED,
    PromotionStage.APPROVED,
    PromotionStage.STAGING,
    PromotionStage.PRODUCTION,
]


class DeploymentState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESSFUL = "successful"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    ROLLED_BACK = "rolled_back"
    DEGRADED = "degraded"


class Role(str, Enum):
    VIEWER = "viewer"
    DEVELOPER = "developer"
    APPROVER = "approver"
    ADMIN = "admin"


ROLE_RANK = {
    Role.VIEWER: 1,
    Role.DEVELOPER: 2,
    Role.APPROVER: 3,
    Role.ADMIN: 4,
}
