# Developer SDK guide

```python
from lsk_sdk import LskClient

with LskClient("http://127.0.0.1:8080", "http://127.0.0.1:8082") as client:
    client.login("developer", "developer-local")
    ds = client.register_dataset("enterprise-risk")
    exp = client.create_experiment("demo")
    job = client.submit_training_job(experiment_id=exp["id"], dataset_id=ds["id"])
    job = client.wait_for_job(job["id"])
```

Supported operations: register dataset, create experiment, submit/monitor/cancel training, register model, evaluate, request promotion, deploy, query deployment, predict, rollback.

Approver login is required to decide promotions and to deploy to production.
