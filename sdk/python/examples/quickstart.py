#!/usr/bin/env python3
"""Minimal SDK example against a local control plane."""

from lsk_sdk import LskClient


def main() -> None:
    with LskClient() as client:
        client.login("developer", "developer-local")
        dataset = client.register_dataset("enterprise-risk", version="v1")
        experiment = client.create_experiment("quickstart")
        job = client.submit_training_job(
            experiment_id=experiment["id"],
            dataset_id=dataset["id"],
            hyperparameters={"epochs": 8},
        )
        job = client.wait_for_job(job["id"])
        print(job["state"], job.get("metrics"))


if __name__ == "__main__":
    main()
