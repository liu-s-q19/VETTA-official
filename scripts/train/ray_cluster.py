"""Own one Ray node, or wait until a cluster has the requested free GPUs.

Ray's Node API is used so cleanup targets this node's processes rather than
the machine-wide process search performed by `ray stop`.
"""
import argparse
import os
from pathlib import Path
import signal
import socket
import threading
import time


def cluster_ready(nodes, available, nnodes, gpus):
    alive = [node for node in nodes if node.get("Alive") and node.get("Resources", {}).get("GPU", 0) >= gpus]
    free = [node for node in alive if available.get(node["NodeID"], {}).get("GPU", 0) >= gpus]
    return len(free) >= nnodes


def wait_cluster(args):
    import ray
    from ray._private.state import available_resources_per_node

    ray.init(address=args.address, logging_level="ERROR")
    try:
        deadline = time.monotonic() + args.timeout
        while True:
            if cluster_ready(ray.nodes(), available_resources_per_node(), args.nnodes, args.gpus):
                print(f"[INFO] {args.nnodes} Ray nodes have at least {args.gpus} free GPUs each", flush=True)
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for free GPUs on all requested Ray nodes")
            print("[INFO] Waiting for Ray nodes/free GPUs", flush=True)
            time.sleep(5)
    finally:
        ray.shutdown()


def start_node(args):
    from ray._private.node import Node
    from ray._private.parameter import RayParams

    head = args.rank == 0
    host, port = args.address.rsplit(":", 1)
    kwargs = dict(
        num_gpus=args.gpus, num_cpus=args.cpus, temp_dir=str(args.temp_dir),
        object_store_memory=args.object_store_memory, include_dashboard=False,
        min_worker_port=int(os.environ.get("RAY_MIN_WORKER_PORT", "52000")),
        max_worker_port=int(os.environ.get("RAY_MAX_WORKER_PORT", "53999")),
    )
    ports = {
        "dashboard_port": ("RAY_DASHBOARD_PORT", 8265),
        "metrics_agent_port": ("RAY_DASHBOARD_AGENT_GRPC_PORT", 54405),
        "dashboard_agent_listen_port": ("RAY_DASHBOARD_AGENT_LISTEN_PORT", 54005),
        "metrics_export_port": ("RAY_METRICS_EXPORT_PORT", 48002),
        "runtime_env_agent_port": ("RAY_RUNTIME_ENV_AGENT_PORT", 51001),
    }
    kwargs.update({key: int(os.environ.get(env, default)) for key, (env, default) in ports.items()})
    reserved = [int(port), *(kwargs[key] for key in ports)]
    if len(set(reserved)) != len(reserved) or any(not 1 <= value <= 65535 for value in reserved):
        raise ValueError("Ray component ports must be distinct valid TCP ports")
    if not 1 <= kwargs["min_worker_port"] <= kwargs["max_worker_port"] <= 65535:
        raise ValueError("Invalid Ray worker port range")
    if any(kwargs["min_worker_port"] <= value <= kwargs["max_worker_port"] for value in reserved):
        raise ValueError("Ray component ports must be outside the worker port range")
    if head:
        kwargs.update(node_ip_address=socket.gethostbyname(host), gcs_server_port=int(port))
    else:
        kwargs["gcs_address"] = args.address
        deadline = time.monotonic() + int(os.environ.get("RAY_START_TIMEOUT", "180"))
        while True:
            try:
                with socket.create_connection((host, int(port)), timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for the Ray head node")
                time.sleep(1)
    if os.environ.get("NODE_IP_ADDRESS"):
        kwargs["node_ip_address"] = os.environ["NODE_IP_ADDRESS"]
    stopped = threading.Event()
    node = Node(RayParams(**kwargs), head=head, shutdown_at_exit=True, spawn_reaper=True)
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    try:
        args.ready_file.write_text(node.gcs_address + "\n")
        print(f"[INFO] Ray node {args.rank} ready at {node.gcs_address}", flush=True)
        missed_heartbeats = 0
        while not stopped.wait(2):
            if node.dead_processes():
                raise RuntimeError("An owned Ray process died")
            if not head:
                # Exit worker launchers once their head node shuts down.
                try:
                    with socket.create_connection((host, int(port)), timeout=2):
                        missed_heartbeats = 0
                except OSError:
                    missed_heartbeats += 1
                    if missed_heartbeats >= 3:
                        return
    finally:
        node.kill_all_processes(check_alive=False, allow_graceful=True, wait=True)
        args.ready_file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("start")
    start.add_argument("--rank", type=int, required=True)
    start.add_argument("--address", required=True)
    start.add_argument("--gpus", type=int, required=True)
    start.add_argument("--cpus", type=int, default=64)
    start.add_argument("--object-store-memory", type=int, default=2 * 1024**3)
    start.add_argument("--temp-dir", type=Path, required=True)
    start.add_argument("--ready-file", type=Path, required=True)
    wait = sub.add_parser("wait")
    wait.add_argument("--address", required=True)
    wait.add_argument("--nnodes", type=int, required=True)
    wait.add_argument("--gpus", type=int, required=True)
    wait.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.action == "start":
        start_node(args)
    else:
        wait_cluster(args)


if __name__ == "__main__":
    main()
