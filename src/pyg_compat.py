"""Import torch_geometric with the installed torch.

torch 2.16 removed ``torch.jit.script``, but torch_geometric 2.8.1 (the latest
release) still calls it at import time as a class decorator. TorchScript is not
used in this project, so a pass-through decorator is installed before the
import. Import PyG through this module: ``from pyg_compat import torch_geometric``.
"""
from __future__ import annotations

import torch

if not hasattr(torch.jit, "script"):
    def _no_script(obj=None, *args, **kwargs):
        return obj

    torch.jit.script = _no_script

import torch_geometric  # noqa: E402
import torch_geometric.data  # noqa: E402,F401

__all__ = ["torch", "torch_geometric"]
