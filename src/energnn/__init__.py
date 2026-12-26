# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
#
# Subpackages are imported lazily (PEP 562): `import energnn.graph` does not load
# `model` (flax, diffrax), `tracker` (mlflow) or `trainer`. `energnn.<sub>` and
# `from energnn import <sub>` still work: the first access imports the subpackage.
import importlib
from typing import TYPE_CHECKING, Any

__all__ = ["converter", "graph", "model", "problem", "tracker", "trainer"]

if TYPE_CHECKING:
    from energnn import converter, graph, model, problem, tracker, trainer  # noqa: F401


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
