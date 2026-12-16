import socket

import pytest

from verl.single_controller.base.worker import WorkerHelper


def test_torch_rendezvous_port_uses_configured_range(monkeypatch):
    monkeypatch.setenv("VETTA_TORCH_PORT_RANGE", "20000:29999")
    port = WorkerHelper()._get_free_port()
    assert 20000 <= port <= 29999


def test_torch_rendezvous_port_rejects_occupied_port(monkeypatch):
    with socket.socket() as occupied:
        occupied.bind(("", 0))
        port = occupied.getsockname()[1]
        monkeypatch.setenv("VETTA_TORCH_PORT_RANGE", f"{port}:{port}")
        with pytest.raises(RuntimeError, match="No free PyTorch rendezvous port"):
            WorkerHelper()._get_free_port()
