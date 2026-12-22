# Interview preparation Q&A

**Why KServe + vLLM instead of Ray Serve for LLMs?**  
vLLM is the production continuous-batching runtime; KServe provides canary, autoscaling, and InferenceService CRDs. Ray remains the training fabric.

**How do you prevent privilege escalation in job specs?**  
Allow-listed entrypoints and images, resource caps, and rejection of privileged/hostPath/serviceAccount fields.

**How does rollback work?**  
Canary traffic is scored for error rate and p95 latency. Crossing thresholds restores the previous model version and writes an audit event.

**What happens on drift?**  
The monitor emits alerts. Retrain and promote still require evaluation and human approval.

**How do you develop without GPUs?**  
CPU Ray Train, PyTorch tabular inference, and a labeled mock LLM. GPU manifests stay unapplied.
