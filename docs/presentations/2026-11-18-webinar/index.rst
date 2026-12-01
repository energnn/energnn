========================
18.11.2026 - LFE Webinar
========================

A hands-on overview of EnerGNN: the data format, the problem interface, the model library and the training, on a
voltage-control use case (the 1354-bus PEGASE network, with the gradient of the objective computed through the
adjoint of the OpenLoadFlow AC power flow).

Recording
=========

.. raw:: html

    <iframe src="https://www.youtube-nocookie.com/embed/g6Ub_gZYslQ?start=40"
            title="Recording of the EnerGNN webinar"
            style="width: 100%; aspect-ratio: 16 / 9; border: 0;" referrerpolicy="strict-origin-when-cross-origin"
            allowfullscreen loading="lazy"></iframe>

`Watch on YouTube <https://youtu.be/g6Ub_gZYslQ?t=40>`_.

Slides
======

.. raw:: html

    <iframe src="https://energnn.github.io/presentations/2026-11-18-webinar/energnn_webinar.pdf"
            title="Slides of the EnerGNN webinar"
            style="width: 100%; aspect-ratio: 16 / 10; border: 0;" loading="lazy"></iframe>

`Download the slides <https://energnn.github.io/presentations/2026-11-18-webinar/energnn_webinar.pdf>`_ (PDF).

Notebook
========

Two notebooks were showcased during the webinar:

- a notebook on the contingency screening use case, on full-scale RTE data: it is not open source, as it contains
  proprietary data;
- a hands-on overview notebook, available below. It is shown with the outputs it was saved with: the documentation
  does not run it.

.. toctree::
    :maxdepth: 1

    hands_on_overview

Running the notebook
====================

The use case needs ``pypowsybl.sensitivity.run_adjoint``, available from pypowsybl 1.17.0, and the notebook also uses
pandapower and the two converter packages, which are installed from their repositories. EnerGNN is installed at the
commit the notebook was last run with, as it uses features that are not released yet:

.. code-block:: bash

    # from the root of the repository
    uv venv .venv-webinar
    uv pip install --python .venv-webinar/bin/python ipykernel nbconvert pandapower "pypowsybl>=1.17.0" \
        "energnn[viz] @ git+https://github.com/energnn/energnn@735f056b4c4842ec8b85075cef76d7cacd216e97" \
        "pypowsybl-to-energnn @ git+https://github.com/energnn/pypowsybl-to-energnn" \
        "pandapower-to-energnn @ git+https://github.com/energnn/pandapower-to-energnn"

Then run the notebook with that kernel, or execute it from the command line:

.. code-block:: bash

    cd docs/presentations/2026-11-18-webinar
    JAX_PLATFORMS=cpu ../../../.venv-webinar/bin/python -m nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=python3 hands_on_overview.ipynb

The whole notebook runs in about five minutes on CPU.

Data
====

The notebook reads two files, stored next to it.

``case1354pegase.mat`` is the MATPOWER case ``case1354pegase`` (Josz, Fliscounakis, Maeght and Panciatici,
*AC Power Flow Data in MATPOWER and QCQP Format: iTesla, RTE Snapshots, and PEGASE*,
`arXiv:1603.01533 <https://arxiv.org/abs/1603.01533>`_), converted from the ``.m`` file of the
`MATPOWER repository <https://github.com/MATPOWER/matpower/blob/master/data/case1354pegase.m>`_ to the ``.mat``
format read by pypowsybl (the numeric matrices ``bus``, ``gen``, ``branch`` and ``gencost`` saved with
``scipy.io.savemat`` under a ``mpc`` struct). The data are fictitious and must not be used for operation or planning;
please cite the paper above when publishing results based on them.

``ieee14.pkl`` is the ready-made graph loaded at the start of the notebook: the IEEE 14-bus network of pypowsybl
(``pypowsybl.network.create_ieee14()``), after an AC power flow, converted with ``pypowsybl-to-energnn`` and saved
with ``Graph.to_pickle``.
