"""Audit package: temporal-leakage audit plus the claims registry and runner.

The temporal-leakage audit lives in :mod:`danon.audit.legacy` (it was the module
``danon/audit.py`` before the claim package needed the path). Its public API is
served lazily so importing a claim submodule never drags the whole cohort audit
into a process that only needs the registry.
"""

from __future__ import annotations

from importlib import import_module


def _legacy():
    return import_module("danon.audit.legacy")


def __getattr__(name):
    return getattr(_legacy(), name)


def __dir__():
    return sorted(set(globals()) | set(dir(_legacy())))
