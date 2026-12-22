# GPU scheduling architecture

## Pools

- CPU pool: control plane, MLflow, CPU training, CPU inference fallback
- GPU pool: tainted `nvidia.com/gpu=present:NoSchedule`, labeled `pool=gpu`

Workloads that need GPUs must set the matching toleration and `nvidia.com/gpu` limit.

## Allocation modes

| Mode | Meaning | Verified here? |
| --- | --- | --- |
| Full GPU | One process owns one device | Only on real GPU hardware |
| Time slicing | Multiple pods share a GPU via NVIDIA time-slicing | Requires GPU Operator config on real GPUs |
| MIG | Hardware partitions on supported GPUs (A100/H100) | Requires MIG-capable hardware |

CPU-only kind/local runs **simulate** scheduling with labels and taints. They do not prove GPU kernel execution.

## Admission

Kueue `ClusterQueue` + `LocalQueue` provide fair sharing and quotas. ResourceQuota caps `nvidia.com/gpu`.

## Operator

Install NVIDIA GPU Operator on GKE/EKS GPU pools. DCGM Exporter feeds Prometheus for utilization and memory pressure.
