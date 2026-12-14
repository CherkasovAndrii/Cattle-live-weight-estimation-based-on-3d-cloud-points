"""Exploratory research runs for the next iteration (see docs/research/).

Owns: one module per question, each writing ``reports/experiments/<name>/``
with a manifest (code and data versions, parameters, seeds) and its tables.
Nothing here is used by the application. Unless a module says otherwise its
results are exploratory: the animals were already used to choose features
and models, so a confirmation needs new data.

Run from the repository root, for example::

    python -m cattle3d.research.join_days --cowdb1 ../CowDatabase
    python -m cattle3d.research.reference_selection
"""
