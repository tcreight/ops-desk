"""Errors the Simulated lab raises instead of making up an answer (ADR-0006)."""

from __future__ import annotations


class NotModeledError(LookupError):
    """Asked for something the current Scenario doesn't model.

    The Simulated lab raises this rather than returning an empty or invented
    value, so an On-call agent can never mistake a gap in the simulation for a
    fact about the Lab.
    """


class InvalidWindowError(ValueError):
    """Asked for a time window that starts after it ends."""
