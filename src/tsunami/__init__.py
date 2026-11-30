"""Tsunami wave modeling package.

Phase 1 contains the 1-D linear long-wave (shallow-water) model solved
with the CTCS scheme, plus the analytical solutions used to validate it.
The modeling code is deliberately free of any UI, plotting, or file I/O
so that it can be read, verified, and later run unchanged in the browser
via Pyodide.
"""

__version__ = "0.1.0"
