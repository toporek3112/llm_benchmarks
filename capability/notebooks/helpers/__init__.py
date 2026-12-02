"""Shared helpers for reading capability benchmark results.

Import CapabilityLoader from here, give it the results folder, and call load
with a campaign name. The returned collection contains run metadata and the
sample DataFrames for each benchmark.
"""

from .loader import (
  BenchmarkData,
  BenchmarkSpec,
  CapabilityCollection,
  CapabilityLoader,
  DEFAULT_BENCHMARKS,
  RunMetadata,
  ScoredSample,
)

__all__ = [
  "BenchmarkData",
  "BenchmarkSpec",
  "CapabilityCollection",
  "CapabilityLoader",
  "DEFAULT_BENCHMARKS",
  "RunMetadata",
  "ScoredSample",
]
