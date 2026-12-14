# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0
import subprocess
import sys

import pytest

SUBPACKAGES = ["converter", "graph", "model", "problem", "tracker", "trainer"]


def _run(code: str) -> None:
    # A fresh interpreter: the test session has already imported every subpackage.
    subprocess.run([sys.executable, "-c", code], check=True)


def test_graph_import_does_not_load_heavy_subpackages():
    _run(
        "import sys, energnn.graph\n"
        "heavy = [m for m in ('energnn.model', 'energnn.tracker', 'energnn.trainer', 'mlflow') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )


@pytest.mark.parametrize("sub", SUBPACKAGES)
def test_subpackage_reachable_as_attribute(sub):
    _run(f"import energnn; assert energnn.{sub}.__name__ == 'energnn.{sub}'")


@pytest.mark.parametrize("sub", SUBPACKAGES)
def test_from_import_subpackage(sub):
    _run(f"from energnn import {sub}; assert {sub}.__name__ == 'energnn.{sub}'")


def test_unknown_attribute_raises():
    import energnn

    with pytest.raises(AttributeError):
        energnn.does_not_exist  # noqa: B018


def test_dir_lists_subpackages():
    import energnn

    assert set(SUBPACKAGES) <= set(dir(energnn))
