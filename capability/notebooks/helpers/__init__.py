"""Shared helpers for reading capability benchmark results.

Import CapabilityLoader from here, give it the results folder, and call load
with a campaign name. The returned collection contains one run metadata
DataFrame and one evaluated samples DataFrame.
"""

from .loader import (
  BenchmarkSpec,
  CapabilityCollection,
  CapabilityLoader,
  DEFAULT_BENCHMARKS,
  RunMetadata,
  ScoredSample,
)

__all__ = [
  "BenchmarkSpec",
  "CapabilityCollection",
  "CapabilityLoader",
  "DEFAULT_BENCHMARKS",
  "RunMetadata",
  "ScoredSample",
]
