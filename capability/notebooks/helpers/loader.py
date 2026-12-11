"""Read saved benchmark results into DataFrames for the notebooks.

Create a CapabilityLoader with the results folder, then call load with a
campaign name such as "gemma-2b_001". The returned collection contains run
metadata and evaluated samples across all configured benchmarks.

This only reads saved results. It does not run benchmarks, change scores,
or write to the result files.
"""

import hashlib
import json
from pydantic_core import ErrorDetails
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isclose
from pathlib import Path
from re import Match
from types import MappingProxyType
from typing import Annotated, ClassVar, Literal, TypeAlias, cast

import pandas as pd
from pydantic import AliasPath, BaseModel, ConfigDict, Field, StrictInt, StrictStr, TypeAdapter, ValidationError
from typing_extensions import override

BinaryScore: TypeAlias = Literal[0, 1]
ScoreFraction: TypeAlias = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
QuestionIdentifier: TypeAlias = Annotated[StrictStr, Field(min_length=1)] | StrictInt
SCORE_FRACTION: TypeAdapter[float] = TypeAdapter(ScoreFraction)
SAMPLE_COLUMNS: tuple[str, ...] = (
  "run_id",
  "campaign",
  "benchmark",
  "concurrency",
  "repetition",
  "question",
  "correct",
  "doc_hash",
  "prompt_hash",
  "response_text_hash",
)


class ScoredSample(BaseModel):
  """The fields shared by one evaluated sample.

  Read the question ID, saved correctness and hashes from a JSONL record.
  Pydantic checks the required fields. as_row leaves out the full response
  text and keeps its hash so answers can be compared later.
  """

  model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)
  columns: ClassVar[tuple[str, ...]] = SAMPLE_COLUMNS
  question: QuestionIdentifier
  correct: BinaryScore
  doc_hash: StrictStr = Field(min_length=1)
  prompt_hash: StrictStr = Field(min_length=1)
  response_text: StrictStr = Field(
    validation_alias=AliasPath("resps", 0, 0),
    repr=False,
  )

  def as_row(self) -> Mapping[str, object]:
    """Return the fields for one sample row as a read-only mapping interface.

    Return the question ID, correctness and hashes. Leave out the full response
    text, but keep its hash so we can check whether answers changed between runs.
    """
    # Hash the saved response so text changes stay visible even when the score is the same.
    return {
      "question": str(self.question),
      "correct": self.correct,
      "doc_hash": self.doc_hash,
      "prompt_hash": self.prompt_hash,
      "response_text_hash": hashlib.sha256(self.response_text.encode()).hexdigest(),
    }


class MathSample(ScoredSample):
  """One evaluated MATH-500 answer.

  Use the saved Math-Verify result as the main score. Keep the older exact
  match result as legacy so we can compare the two without mixing them up.
  """

  columns: ClassVar[tuple[str, ...]] = (*ScoredSample.columns, "subject", "level", "legacy", "no_final_marker")
  question: QuestionIdentifier = Field(validation_alias=AliasPath("doc", "unique_id"))
  correct: BinaryScore = Field(validation_alias="math_verify")
  subject: StrictStr = Field(validation_alias=AliasPath("doc", "subject"))
  level: StrictInt | StrictStr = Field(validation_alias=AliasPath("doc", "level"))
  legacy: BinaryScore = Field(validation_alias="exact_match")

  @override
  def as_row(self) -> Mapping[str, object]:
    """Return the sample with its subject, level and legacy score.

    Also mark whether the response is missing "Final Answer:". This flag does
    not change the saved correctness result.
    """
    # Keep exact match for comparison. Math-Verify stays the main score.
    return {
      **super().as_row(),
      "subject": self.subject,
      "level": self.level,
      "legacy": self.legacy,
      "no_final_marker": "Final Answer:" not in self.response_text,
    }


class IFEvalSample(ScoredSample):
  """One IFEval response with its instruction results.

  correct tells us whether the whole prompt passed the strict checks.
  Keep the individual instruction results in order so we can also calculate
  instruction scores later.
  """

  columns: ClassVar[tuple[str, ...]] = (
    *ScoredSample.columns,
    "prompt_level_strict_acc",
    "prompt_level_loose_acc",
    "inst_level_strict_count",
    "inst_level_loose_count",
    "instruction_count",
    "inst_level_strict_flags",
    "inst_level_loose_flags",
    "instruction_families",
    "empty_response",
  )
  question: QuestionIdentifier = Field(validation_alias=AliasPath("doc", "key"))
  correct: BinaryScore = Field(validation_alias="prompt_level_strict_acc")
  strict_flags: list[BinaryScore] = Field(validation_alias="inst_level_strict_acc", min_length=1)
  loose_flags: list[BinaryScore] = Field(validation_alias="inst_level_loose_acc", min_length=1)
  loose_prompt: BinaryScore = Field(validation_alias="prompt_level_loose_acc")
  instruction_ids: list[StrictStr] = Field(validation_alias=AliasPath("doc", "instruction_id_list"))

  @override
  def as_row(self) -> Mapping[str, object]:
    """Return prompt scores and individual instruction results.

    :raises ValueError: If instruction lists have different lengths.
    """
    if not len(self.strict_flags) == len(self.loose_flags) == len(self.instruction_ids):
      raise ValueError("instruction lists have different lengths")

    return {
      **super().as_row(),
      "prompt_level_strict_acc": self.correct,
      "prompt_level_loose_acc": self.loose_prompt,
      "inst_level_strict_count": sum(self.strict_flags),
      "inst_level_loose_count": sum(self.loose_flags),
      "instruction_count": len(self.strict_flags),
      "inst_level_strict_flags": self.strict_flags,
      "inst_level_loose_flags": self.loose_flags,
      "instruction_families": [instruction_id.split(":")[0] for instruction_id in self.instruction_ids],
      "empty_response": not self.response_text.strip(),
    }


class MMLUProSample(ScoredSample):
  """One MMLU-Pro answer with its subject and answer choices.

  Add the subject to the question ID so questions from different subjects
  do not get mixed up. Keep invalid answers in the data with their saved
  correctness result.
  """

  columns: ClassVar[tuple[str, ...]] = (*ScoredSample.columns, "subject", "invalid", "outside_options")
  question: QuestionIdentifier = Field(validation_alias=AliasPath("doc", "question_id"))
  correct: BinaryScore = Field(validation_alias="exact_match")
  subject: StrictStr = Field(validation_alias=AliasPath("doc", "category"), min_length=1)
  options: list[StrictStr] = Field(validation_alias=AliasPath("doc", "options"), min_length=1)
  extracted_answer: object = Field(validation_alias=AliasPath("filtered_resps", 0))

  @override
  def as_row(self) -> Mapping[str, object]:
    """Return the question, subject, score and answer checks.

    Use "subject:question_id" as the question ID. Mark answers that are not a
    single letter from A to J, and letters outside the actual answer choices.
    These checks do not replace the saved correctness result.
    """
    # Keep spaces in subject names instead of changing them to match filenames.
    answer = self.extracted_answer
    valid_letter = False
    outside_options = False
    if isinstance(answer, str) and len(answer) == 1 and answer in "ABCDEFGHIJ":
      valid_letter = True
      outside_options = ord(answer) - ord("A") >= len(self.options)
    return {
      **super().as_row(),
      "question": f"{self.subject}:{self.question}",
      "subject": self.subject,
      "invalid": not valid_letter,
      "outside_options": outside_options,
    }


class HumanEvalSample(ScoredSample):
  """One HumanEval+ answer with its saved test results.

  correct is one only when both the base and extended tests passed.
  base_correct only tells us about the base tests. We read these saved
  results without running the generated code again.
  """

  columns: ClassVar[tuple[str, ...]] = (*ScoredSample.columns, "base_correct")
  question: QuestionIdentifier = Field(validation_alias=AliasPath("doc", "task_id"))
  correct: BinaryScore = Field(validation_alias="pass@1_plus")
  base_correct: BinaryScore = Field(validation_alias="pass@1")

  @override
  def as_row(self) -> Mapping[str, object]:
    """Return the joint test result and the separate base test result.

    Raise ValueError if the joint result says success but the base result says
    failure, since passing both sets of tests must include passing the base tests.
    """
    # This score is for passing both test sets in one attempt.
    if self.correct > self.base_correct:
      raise ValueError("joint success cannot exceed base success")
    return {**super().as_row(), "base_correct": self.base_correct}


class BenchmarkSpec(BaseModel):
  """The settings needed to read one benchmark.

  Define the benchmark's directory, the score to read, the expected number of questions,
  and the sample class that reads each JSONL record. Creating these settings
  does not read any files.
  """

  model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
  directory: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
  name: StrictStr = Field(min_length=1)
  task_key: StrictStr = Field(min_length=1)
  primary_metric: StrictStr = Field(min_length=1)
  expected_tasks: int = Field(strict=True, gt=0)
  scored_samples_type: type[ScoredSample]


DEFAULT_BENCHMARKS: Mapping[str, BenchmarkSpec] = MappingProxyType(
  {
    "humanevalplus": BenchmarkSpec(
      directory="humanevalplus",
      name="HumanEval+",
      task_key="humanevalplus",
      primary_metric="pass@1_plus,none",
      expected_tasks=164,
      scored_samples_type=HumanEvalSample,
    ),
    "mmlu_pro": BenchmarkSpec(
      directory="mmlu_pro",
      name="MMLU-Pro",
      task_key="mmlu_pro_pinned",
      primary_metric="exact_match,custom-extract",
      expected_tasks=12032,
      scored_samples_type=MMLUProSample,
    ),
    "ifeval": BenchmarkSpec(
      directory="ifeval",
      name="IFEval",
      task_key="ifeval_pinned",
      primary_metric="prompt_level_strict_acc,none",
      expected_tasks=541,
      scored_samples_type=IFEvalSample,
    ),
    "math500": BenchmarkSpec(
      directory="math500",
      name="MATH-500",
      task_key="minerva_math500_pinned",
      primary_metric="math_verify,none",
      expected_tasks=500,
      scored_samples_type=MathSample,
    ),
  }
)


class RunMetadata(BaseModel):
  """The metadata collected for one run.

  Keep the run settings, file paths and saved score. status tells us whether
  we can use the run, and reason explains why we cannot. saved_score_pct is
  the score in percent.

  raw_result_metadata holds the full results JSON. timing keeps the fields
  read from date.txt. Both are included in the run metadata DataFrame.
  """

  model_config = ConfigDict(
    validate_assignment=True,
    extra="forbid",
    hide_input_in_errors=True,
    allow_inf_nan=False,
  )
  run_id: str
  campaign: str
  benchmark: str
  concurrency: int = Field(strict=True, gt=0)
  repetition: int = Field(strict=True, gt=0)
  expected_tasks: int = Field(strict=True, gt=0)
  run_directory: Path
  model: StrictStr | None = None
  result_path: Path | None = None
  sample_paths: tuple[Path, ...] = ()
  status: Literal["pending", "invalid", "completed"] = "pending"
  reason: str = ""
  scored_tasks: int = Field(default=0, strict=True, ge=0)
  saved_score_pct: float | None = Field(default=None, ge=0, le=100)
  raw_result_metadata: dict[str, object] = Field(default_factory=dict, repr=False)
  timing: dict[str, str] = Field(default_factory=dict, repr=False)


class _ResultManifest(BaseModel):
  """The fields we need from a run's results JSON.

  Read the model settings, task settings and saved scores. The other fields
  are still kept in RunMetadata.raw_result_metadata.
  """

  model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)
  model_name: StrictStr = Field(validation_alias=AliasPath("config", "model_args", "model"))
  config: dict[str, object]
  configs: dict[str, dict[str, object]] = Field(min_length=1)
  results: dict[str, dict[str, object]] = Field(default_factory=dict)
  status: StrictStr | None = None


@dataclass(frozen=True)
class CapabilityCollection:
  """The result of loading one campaign.

  run_metadata includes every discovered run. evaluated_samples includes
  only samples from validated runs. Join the tables on run_id.
  """

  campaign: str
  results_directory: Path
  run_metadata: pd.DataFrame = field(repr=False)
  evaluated_samples: pd.DataFrame = field(repr=False)


@dataclass(frozen=True)
class CapabilityLoader:
  """Read saved benchmark results.

  Creating a loader only stores the results folder and benchmark specifications.
  Default Benchmark specifications are defined in :data:`DEFAULT_BENCHMARKS`.

  Call :func:`load` with a campaign name to read its metadata and evaluated samples.

  Example:

  .. code-block:: python

    loader = CapabilityLoader("capability/results")
    collection = loader.load("gemma-2b_001")
  """

  results_directory: Path | str
  benchmarks_specs: Mapping[str, BenchmarkSpec] = field(default_factory=lambda: DEFAULT_BENCHMARKS)

  def load(self, campaign: str) -> CapabilityCollection:
    """Read the runs metadata and evaluated samples for one campaign.

    Campaign is the folder name, for example "gemma-2b_001". Return a
    CapabilityCollection with run metadata and evaluated samples across benchmarks.
    Runs that cannot be used stay in the metadata with a reason, but add no sample rows.
    A campaign with no runs returns empty tables with the configured columns.

    Raise FileNotFoundError if the results folder does not exist.

    Raise ValueError for a campaign name containing a path or duplicate benchmark folder settings.

    Note: Each call reads the files again. It does not run benchmarks or change files.
    """

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", campaign):
      raise ValueError("campaign must be one directory name, not a path")

    results_directory: Path = Path(self.results_directory).expanduser().resolve()

    if not results_directory.is_dir():
      raise FileNotFoundError(results_directory)

    self._validate_benchmark_specs()

    metadata_rows: list[dict[str, object]] = []
    sample_rows: list[dict[str, object]] = []
    sample_columns: list[str] = list[str](SAMPLE_COLUMNS)

    for benchmark_spec in sorted(self.benchmarks_specs.values(), key=lambda item: item.directory):
      # append missing columns for final scored samples df
      for column in benchmark_spec.scored_samples_type.columns:
        if column not in sample_columns:
          sample_columns.append(column)

      campaign_path: Path = results_directory / benchmark_spec.directory / campaign

      for concurrency, repetition, run_directory in self._discover_runs(campaign_path):
        run, rows = self._read_run(
          benchmark_spec=benchmark_spec,
          campaign=campaign,
          results_directory=results_directory,
          concurrency=concurrency,
          repetition=repetition,
          run_directory=run_directory,
        )

        sample_rows.extend(rows)
        metadata_rows.append(run.model_dump())

    return CapabilityCollection(
      campaign=campaign,
      results_directory=results_directory,
      run_metadata=pd.DataFrame(metadata_rows, columns=list(RunMetadata.model_fields)),
      evaluated_samples=pd.DataFrame(sample_rows, columns=sample_columns),
    )

  def _validate_benchmark_specs(self) -> None:
    """Ensure each benchmark key matches its configured directory.

    Raises ValueError: If a benchmark key differs from its directory.
    """
    for key, benchmark_spec in self.benchmarks_specs.items():
      if key != benchmark_spec.directory:
        raise ValueError(f"Benchmark key {key!r} does not match directory {benchmark_spec.directory!r}")

  @staticmethod
  def _discover_runs(campaign_path: Path) -> list[tuple[int, int, Path]]:
    """Find run directories in numeric concurrency and repetition order."""

    run_directories: list[tuple[int, int, Path]] = []

    for run_directory in campaign_path.glob("c*/run-*"):
      concurrency_match: Match[str] | None = re.fullmatch(r"c([1-9]\d*)", run_directory.parent.name)
      repetition_match: Match[str] | None = re.fullmatch(r"run-([1-9]\d*)", run_directory.name)

      if run_directory.is_dir() and concurrency_match and repetition_match:
        run_directories.append((int(concurrency_match[1]), int(repetition_match[1]), run_directory))

    return sorted(run_directories)

  def _read_run(self, benchmark_spec: BenchmarkSpec, campaign: str, results_directory: Path, concurrency: int, repetition: int, run_directory: Path) -> tuple[RunMetadata, list[dict[str, object]]]:
    """Read and create :data:`RunMetadata` for one run and return sample rows only if it passes."""

    run: RunMetadata = RunMetadata(
      run_id=run_directory.relative_to(results_directory).as_posix(),
      campaign=campaign,
      benchmark=benchmark_spec.name,
      concurrency=concurrency,
      repetition=repetition,
      expected_tasks=benchmark_spec.expected_tasks,
      run_directory=run_directory,
    )

    result_paths: list[Path] = sorted(run_directory.glob("*/results_*.json"))

    if len(result_paths) != 1:
      run.reason = "missing results JSON" if not result_paths else "ambiguous results JSON"
      return run, []

    result_path: Path = result_paths[0]
    run.result_path = result_path

    try:
      raw_result_metadata: object = cast(object, json.loads(s=run.result_path.read_text()))
      run.raw_result_metadata = cast(dict[str, object], raw_result_metadata)
      manifest: _ResultManifest = _ResultManifest.model_validate(obj=run.raw_result_metadata)
      run.model = manifest.model_name
      self._read_timing(run)

      incomplete_reason: str | None = self._incomplete_reason(result_status=manifest.status, timing=run.timing)

      if incomplete_reason is not None:
        run.reason = incomplete_reason
        return run, []

      # The manifest validated the model name inside this JSON object.
      model_args: dict[str, object] = cast(dict[str, object], manifest.config["model_args"])

      if model_args["num_concurrent"] != run.concurrency:
        raise ValueError("recorded concurrency disagrees with the run directory")

      saved_score: object = manifest.results[benchmark_spec.task_key][benchmark_spec.primary_metric]
      saved_score_pct: float = 100 * SCORE_FRACTION.validate_python(saved_score)
      run.saved_score_pct = saved_score_pct

      if not self._record_sample_paths(run, result_path, manifest):
        run.reason = "missing or unexpected timestamp-matched scored JSONL shards"
        return run, []

    except (OSError, KeyError, TypeError, ValueError) as error:
      self._mark_invalid(run, result_path.name, error=error)
      return run, []

    sample_rows: list[dict[str, object]] = self._read_samples(run, benchmark_spec, result_path.name, saved_score_pct)

    if sample_rows:
      run.status = "completed"

    return run, sample_rows

  @staticmethod
  def _read_timing(run: RunMetadata) -> None:
    """Record date.txt entries, keeping fields read before a malformed line."""

    timing_path: Path = run.run_directory / "date.txt"
    if timing_path.is_file():
      for line in timing_path.read_text().splitlines():
        if line.strip():
          key, separator, value = line.partition("=")
          if not separator:
            raise ValueError("malformed date.txt entry")
          run.timing[key] = value

  @staticmethod
  def _incomplete_reason(result_status: str | None, timing: dict[str, str]) -> str | None:
    """Require at least one completion record and reject conflicting evidence."""

    if result_status not in (None, "completed"):
      return f"results status: {result_status}"
    if timing.get("status", "completed") != "completed":
      return "date.txt does not report completion"
    if timing.get("exit_code", "0") not in ("", "0"):
      return "date.txt reports a nonzero exit code"
    if result_status != "completed" and timing.get("status") != "completed":
      return "completion is unverified"
    return None

  @staticmethod
  def _record_sample_paths(run: RunMetadata, result_path: Path, manifest: _ResultManifest) -> bool:
    """Record sample paths and report whether they match the configured shards."""

    timestamp: str = result_path.stem.removeprefix("results_")
    run.sample_paths = tuple(sorted(result_path.parent.glob(pattern=f"samples_*_{timestamp}.jsonl")))
    expected_names: set[str] = {f"samples_{task_key}_{timestamp}.jsonl" for task_key in manifest.configs}
    return {path.name for path in run.sample_paths} == expected_names

  def _read_samples(self, run: RunMetadata, benchmark_spec: BenchmarkSpec, result_name: str, saved_score_pct: float) -> list[dict[str, object]]:
    """Read and validate the run's samples without admitting partial rows."""
    # A custom sample may emit a key declared only by another benchmark.
    benchmark_columns: set[str] = {*SAMPLE_COLUMNS, *benchmark_spec.scored_samples_type.columns}
    sample_rows: list[dict[str, object]] = []
    location: str = result_name

    try:
      for sample_path in run.sample_paths:
        with sample_path.open() as sample_stream:
          for line_number, sample_line in enumerate(sample_stream, start=1):
            if not sample_line.strip():
              continue

            location = f"{sample_path.name}:{line_number}"
            sample: ScoredSample = benchmark_spec.scored_samples_type.model_validate_json(json_data=sample_line)
            sample_fields: dict[str, object] = {column: value for column, value in sample.as_row().items() if column in benchmark_columns}
            sample_rows.append(
              {
                "run_id": run.run_id,
                "campaign": run.campaign,
                "benchmark": run.benchmark,
                "concurrency": run.concurrency,
                "repetition": run.repetition,
                **sample_fields,
              }
            )
      run.scored_tasks = len(sample_rows)
      self._validate_samples(sample_rows, run.expected_tasks, saved_score_pct)
    except (OSError, KeyError, TypeError, ValueError) as error:
      self._mark_invalid(run, location, error)
      return []
    return sample_rows

  @staticmethod
  def _validate_samples(sample_rows: list[dict[str, object]], expected_tasks: int, saved_score_pct: float) -> None:
    """Check task coverage, question uniqueness and agreement with the saved score."""

    question_ids: list[object] = [row["question"] for row in sample_rows]

    if len(sample_rows) != expected_tasks or len(set(question_ids)) != len(question_ids):
      raise ValueError("task count or unique task IDs do not match the benchmark")

    observed_score: float = sum(cast(BinaryScore, row["correct"]) for row in sample_rows) / len(sample_rows)
    if not isclose(observed_score * 100, saved_score_pct, rel_tol=1e-10, abs_tol=1e-10):
      raise ValueError("stored primary score disagrees with the scored samples")

  @staticmethod
  def _mark_invalid(run: RunMetadata, location: str, error: OSError | KeyError | TypeError | ValueError) -> None:
    """Record the failure location without exposing response text."""

    if isinstance(error, ValidationError):
      detail: ErrorDetails = error.errors(include_input=False, include_url=False)[0]
      field_name: str = ".".join(str(part) for part in detail["loc"])
      run.reason = f"{location}: invalid field {field_name} ({detail['type']})"
    elif isinstance(error, json.JSONDecodeError):
      run.reason = f"{location}: malformed JSON"
    elif isinstance(error, ValueError):
      run.reason = f"{location}: {error}"
    else:
      run.reason = f"{location}: unreadable artifact or missing required metadata ({type(error).__name__})"

    run.status = "invalid"
