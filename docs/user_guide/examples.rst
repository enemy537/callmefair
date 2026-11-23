Examples
========

A series of notebooks in `examples/notebooks <https://github.com/enemy537/callmefair/tree/main/examples/notebooks>`__ on GitHub walks through the library. Run them in
order; each builds on the previous one. The shared helpers live in the
`fhg_examples <https://github.com/enemy537/callmefair/tree/main/examples/notebooks/fhg_examples>`__ package next to them (``datasets``, ``preprocessing``, ``tradeoff``).

1. `00_data_and_preprocessing <https://github.com/enemy537/callmefair/blob/main/examples/notebooks/00_data_and_preprocessing.ipynb>`__: turn the raw datasets into model-ready tables, define the
   privileged and unprivileged groups, and check the result against the shipped CSVs.
2. `01_fairness_fundamentals <https://github.com/enemy537/callmefair/blob/main/examples/notebooks/01_fairness_fundamentals.ipynb>`__: split data and train with ``BMInterface``, compute SPD and
   DI by hand and with ``BMMetrics``, and combine five metrics into one fairness score.
3. `02_bias_search <https://github.com/enemy537/callmefair/blob/main/examples/notebooks/02_bias_search.ipynb>`__: rank sensitive attributes and their intersections with ``BiasSearch``.
4. `03_bias_mitigation <https://github.com/enemy537/callmefair/blob/main/examples/notebooks/03_bias_mitigation.ipynb>`__: apply pre-, in- and post-processing mitigation by hand and with
   ``BMGridSearch``.
5. `04_tradeoff_map <https://github.com/enemy537/callmefair/blob/main/examples/notebooks/04_tradeoff_map.ipynb>`__: compare mitigations with the degraded-model baseline
   (:doc:`/user_guide/tradeoff_map_guide`).
6. `05_advanced_models_and_hardware <https://github.com/enemy537/callmefair/blob/main/examples/notebooks/05_advanced_models_and_hardware.ipynb>`__: compare model families, register your own, and
   choose hardware.
7. `06_audit_external_predictions <https://github.com/enemy537/callmefair/blob/main/examples/notebooks/06_audit_external_predictions.ipynb>`__: audit a CSV of predictions from a model trained outside
   callmefair (:doc:`/user_guide/audit_guide`).

To run them, from a clone of the repository:

.. code-block:: bash

   uv pip install -e ".[dev]"
   python -m ipykernel install --user --name callmefair
   cd examples/notebooks && jupyter lab

Select the ``callmefair`` kernel. Raw data files are optional and only needed to reproduce
the preprocessing; see `examples/data/raw/README.md <https://github.com/enemy537/callmefair/blob/main/examples/data/raw/README.md>`__.
