variable "project_id" {
  type        = string
  description = "GCP project ID. Required. This module never applies itself."
}

variable "region" {
  type    = string
  default = "us-central1"
}

variable "cluster_name" {
  type    = string
  default = "lsk-ml-gke"
}

variable "network_name" {
  type    = string
  default = "lsk-ml-vpc"
}

variable "cpu_machine_type" {
  type    = string
  default = "e2-standard-4"
}

variable "cpu_node_count" {
  type    = number
  default = 2
}

variable "enable_gpu_pool" {
  type        = bool
  default     = false
  description = "Optional NVIDIA GPU node pool. Leave false to avoid GPU cost."
}

variable "gpu_machine_type" {
  type    = string
  default = "n1-standard-8"
}

variable "gpu_accelerator" {
  type    = string
  default = "nvidia-tesla-t4"
}

variable "gpu_node_count" {
  type    = number
  default = 1
}

variable "artifact_bucket_name" {
  type    = string
  default = ""
}

variable "db_tier" {
  type    = string
  default = "db-custom-2-7680"
}

variable "labels" {
  type = map(string)
  default = {
    platform    = "lsk-ml"
    environment = "dev"
    cost_center = "ml-platform"
  }
}
