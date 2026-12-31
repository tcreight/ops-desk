"""Everything that can stop the On-call agent, as messages a person can act on."""

from __future__ import annotations


class OncallError(Exception):
    """Base class. The message is written for whoever ran the agent."""


class CannotInvestigateError(OncallError):
    """The Investigation never started: no key, no Desk or no such Incident."""


class InvestigationStoppedError(OncallError):
    """The Investigation started but ended without a Finding."""
