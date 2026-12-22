variable "region" {
  type    = string
  default = "us-east-1"
}

variable "cluster_name" {
  type    = string
  default = "lsk-ml-eks"
}

variable "vpc_cidr" {
  type    = string
  default = "10.40.0.0/16"
}

variable "cpu_instance_type" {
  type    = string
  default = "m6i.xlarge"
}

variable "cpu_desired_size" {
  type    = number
  default = 2
}

variable "enable_gpu_pool" {
  type    = bool
  default = false
}

variable "gpu_instance_type" {
  type    = string
  default = "g4dn.xlarge"
}

variable "gpu_desired_size" {
  type    = number
  default = 1
}

variable "tags" {
  type = map(string)
  default = {
    platform    = "lsk-ml"
    environment = "dev"
  }
}
