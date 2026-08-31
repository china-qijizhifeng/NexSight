#!/usr/bin/env python3
"""Submit the Vision MCP server as a Volcano job with open intra-cluster ingress."""

import argparse
import os
from pathlib import Path

import yaml

from northmirror.api.infrawave import infrawave_register_job_info_by_upload_yaml
from northmirror.launcher import MAPS_TO_NORTH_JOB_TYPE
from northmirror.launcher.create_job import build_job_yaml, create_job_folder, sanity_check
from northmirror.utils import get_username_and_password, rewrite_job_name


def _parse_env_vars(value: str | None) -> list[dict[str, str]]:
    if not value:
        return []

    env = []
    for item in value.split(","):
        if not item:
            continue
        key, sep, val = item.partition(":")
        if not sep or not key:
            raise ValueError(f"Invalid env pair {item!r}, expected KEY:VALUE")
        env.append({"name": key, "value": val})
    return env


def _ensure_mcp_port(template: dict, port: int) -> None:
    task = template["spec"]["tasks"][0]
    containers = task["template"]["spec"]["containers"]
    container = containers[0]
    ports = container.setdefault("ports", [])
    if not any(p.get("containerPort") == port for p in ports):
        ports.append({"name": "mcp", "containerPort": port, "protocol": "TCP"})


def _open_volcano_svc_ingress(template: dict) -> None:
    # Volcano's svc plugin creates a headless service and, by default, a
    # NetworkPolicy that only allows pods from the same job to access it.
    # MCP clients usually run in a different job, so disable that policy.
    plugins = template["spec"].setdefault("plugins", {})
    svc_args = plugins.get("svc") or []
    filtered = [arg for arg in svc_args if not arg.startswith("--disable-network-policy")]
    filtered.append("--disable-network-policy=true")
    plugins["svc"] = filtered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit Vision MCP server job")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--mcp-port", type=int, default=8000)
    parser.add_argument("--nproc-per-node", type=int, default=1)
    parser.add_argument("--gpu-per-node", type=int, default=1)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--mem-per-proc", type=int, default=-1)
    parser.add_argument("--cluster", default="bp")
    parser.add_argument("--k8s-namespace", default="bg-agentic-coding")
    parser.add_argument("--k8s-queue", default="bg-agentic-coding")
    parser.add_argument("--k8s-images", required=True)
    parser.add_argument("--k8s-priority", type=int, default=3)
    parser.add_argument("--k8s-ttl", type=int, default=500)
    parser.add_argument("--k8s-labels", default=None)
    parser.add_argument("--user-env-var", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.job_type = "bash"
    args.user_cmd = args.command
    args.k8s_no_hostnetwork = False
    args.k8s_reclaim = True
    args.world_size = args.nproc_per_node * args.nnodes

    username, password = get_username_and_password()
    args.username = username
    args.password = password
    args.user_uid = os.getuid()
    sanity_check(args)

    workspace = str(Path(args.workspace).resolve())
    k8s_job_name = rewrite_job_name(args.job_name)
    job_root_path = Path(workspace) / "RUN" / args.job_name
    create_job_folder(args.job_name, str(job_root_path))

    job_type = MAPS_TO_NORTH_JOB_TYPE[args.job_type]
    common_env = _parse_env_vars(args.user_env_var)
    template = build_job_yaml(
        user_uid=args.user_uid,
        cmd=args.user_cmd,
        common_env=common_env,
        username=username,
        job_type=job_type,
        cluster=args.cluster,
        nproc_per_node=args.nproc_per_node,
        gpu_per_node=args.gpu_per_node,
        nnodes=args.nnodes,
        k8s_queue=args.k8s_queue,
        k8s_labels=args.k8s_labels,
        k8s_job_name=k8s_job_name,
        k8s_namespace=args.k8s_namespace,
        k8s_priority=args.k8s_priority,
        k8s_reclaim=args.k8s_reclaim,
        k8s_ttl=args.k8s_ttl,
        k8s_images=args.k8s_images,
        k8s_no_hostnetwork=args.k8s_no_hostnetwork,
        mem_per_proc=args.mem_per_proc,
    )

    _ensure_mcp_port(template, args.mcp_port)
    _open_volcano_svc_ingress(template)

    saved_yaml_path = job_root_path / f"{k8s_job_name}.yaml"
    saved_yaml_path.write_text(yaml.dump(template, default_flow_style=False))

    print("k8s vcjob will be submitted with MCP ingress opened.")
    print(f"saved_yaml_path: {saved_yaml_path}")
    print(f"svc plugin args: {template['spec']['plugins']['svc']}")
    print(f"mcp port: {args.mcp_port}")
    if args.dry_run:
        print("dry-run enabled, not submitting.")
        return

    data = infrawave_register_job_info_by_upload_yaml(
        username=username,
        password=password,
        is_small_job=False,
        yamlPath=str(saved_yaml_path),
    )
    print(data)
    response_data = data.get("data") if isinstance(data, dict) else None
    job_uuid = response_data.get("job_uuid") if isinstance(response_data, dict) else None
    if job_uuid:
        service_health = f"http://{job_uuid}.{args.k8s_namespace}.svc.cluster.local:{args.mcp_port}/health"
        pod_health = f"http://{job_uuid}-master-0.{job_uuid}.{args.k8s_namespace}.svc.cluster.local:{args.mcp_port}/health"
        print(f"MCP service health URL: {service_health}")
        print(f"MCP pod health URL: {pod_health}")
    else:
        print("MCP job submitted, but the platform response did not include job_uuid.")
        print("After the pod starts, read MCP_ENDPOINT_FILE for the current Pod IP/FQDN.")


if __name__ == "__main__":
    main()
