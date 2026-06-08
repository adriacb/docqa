"""
Fixtures y configuración global de pytest.

Markers disponibles:
  - gpu: requiere CUDA + modelos descargados (~12 GB VRAM)
         se saltan automáticamente si no hay GPU disponible.

Uso:
  pytest                    # sólo tests sin GPU
  pytest -m gpu             # sólo tests de GPU (requiere entorno local)
  pytest -m "not gpu"       # excluir GPU (p.ej. en CI)
"""
from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "gpu: test que requiere CUDA y modelos descargados")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skipea automáticamente los tests gpu si CUDA no está disponible."""
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
    except ImportError:
        cuda_ok = False

    if cuda_ok:
        return  # nada que hacer, dejar correr

    skip_no_gpu = pytest.mark.skip(reason="CUDA no disponible — pasa -m gpu en local")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_no_gpu)
