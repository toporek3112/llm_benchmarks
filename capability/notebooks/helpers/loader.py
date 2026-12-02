"""Read saved benchmark results into DataFrames for the notebooks.

Create a CapabilityLoader with the results folder, then call load with a
campaign name such as "gemma-2b_001". The returned collection contains run
metadata and a sample DataFrame for each benchmark.

This only reads saved results. It does not run benchmarks, change scores,
or write to the result files.
"""

from dataclasses import dataclass, field
import hashlib
import json
from math import isclose
from pathlib import Path
import re
from typing import Annotated, Any, ClassVar, Literal

import pandas as pd
from pydantic import (
  AliasPath,
  BaseModel,
  ConfigDict,
  Field,
  StrictInt,
  StrictStr,
  TypeAdapter,
  ValidationError,
)


BinaryScore = Literal[0, 1]
ScoreFraction = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
SCORE_FRACTION = TypeAdapter(ScoreFraction)
QuestionIdentifier = Annotated[StrictStr, Field(min_length=1)] | StrictInt
SAMPLE_COLUMNS = (
  "run_id", "campaign", "benchmark", "concurrency", "repetition",
  "question", "correct", "doc_hash", "prompt_hash", "text_hash",
)


class ScoredSample(BaseModel):
  """The fields shared by one evaluated sample.

  Read the question ID, saved correctness and hashes from a JSONL record.
  Pydantic checks the required fields. as_row leaves out the full response
  text and keeps its hash so we can compare answers later.
  """

  model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)
  diagnostic_columns: ClassVar[tuple[str, ...]] = ()
  question: QuestionIdentifier
  correct: BinaryScore
  doc_hash: StrictStr = Field(min_length=1)
  prompt_hash: StrictStr = Field(min_length=1)
  response_text: StrictStr = Field(
    validation_alias=AliasPath("resps", 0, 0),
    repr=False,
  )

  def as_row(self) -> dict[str, Any]:
    """Make a DataFrame row for this sample.

    Return the question ID, correctness and hashes. Leave out the full response
    text, but keep its hash so we can check whether answers changed between runs.
    """
    # Hash the saved response so text changes stay visible even when the score is the same.
    return {
      "question": str(self.question),
      "correct": self.correct,
      "doc_hash": self.doc_hash,
      "prompt_hash": self.prompt_hash,
      "text_hash": hashlib.sha256(self.response_text.encode()).hexdigest(),
    }


class MathSample(ScoredSample):
  """One evaluated MATH-500 answer.

  Use the saved Math-Verify result as the main score. Keep the older exact
  match result as legacy so we can compare the two without mixing them up.
  """
  diagnostic_columns = ("subject", "level", "legacy", "no_final_marker")
  question: QuestionIdentifier = Field(validation_alias=AliasPath("doc", "unique_id"))
  correct: BinaryScore = Field(validation_alias="math_verify")
  subject: StrictStr = Field(validation_alias=AliasPath("doc", "subject"))
  level: StrictInt | StrictStr = Field(validation_alias=AliasPath("doc", "level"))
  legacy: BinaryScore = Field(validation_alias="exact_match")

  def as_row(self) -> dict[str, Any]:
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
  diagnostic_columns = (
    "strict_count", "loose_count", "instructions", "loose_prompt",
    "empty_response", "families", "strict_flags",
  )
  question: QuestionIdentifier = Field(validation_alias=AliasPath("doc", "key"))
  correct: BinaryScore = Field(validation_alias="prompt_level_strict_acc")
  strict_flags: list[BinaryScore] = Field(validation_alias="inst_level_strict_acc", min_length=1)
  loose_flags: list[BinaryScore] = Field(validation_alias="inst_level_loose_acc", min_length=1)
  loose_prompt: BinaryScore = Field(validation_alias="prompt_level_loose_acc")
  instruction_ids: list[StrictStr] = Field(validation_alias=AliasPath("doc", "instruction_id_list"))

  def as_row(self) -> dict[str, Any]:
    """Count the passed instructions and return the prompt's sample row.

    Keep strict and loose counts, the total number of instructions, and the
    instruction flags and families. Raise ValueError if the instruction lists
    have different lengths because their results would no longer line up.
    """
    # Keep each prompt and its instructions together for the later analysis.
    if not len(self.strict_flags) == len(self.loose_flags) == len(self.instruction_ids):
      raise ValueError("instruction lists have different lengths")
    return {
      **super().as_row(),
      "strict_count": sum(self.strict_flags),
      "loose_count": sum(self.loose_flags),
      "instructions": len(self.strict_flags),
      "loose_prompt": self.loose_prompt,
      "empty_response": not self.response_text.strip(),
      "families": [instruction_id.split(":")[0] for instruction_id in self.instruction_ids],
      "strict_flags": self.strict_flags,
    }


class MMLUProSample(ScoredSample):
  """One MMLU-Pro answer with its subject and answer choices.

  Add the subject to the question ID so questions from different subjects
  do not get mixed up. Keep invalid answers in the data with their saved
  correctness result.
  """
  diagnostic_columns = ("subject", "invalid", "outside_options")
  question: QuestionIdentifier = Field(validation_alias=AliasPath("doc", "question_id"))
  correct: BinaryScore = Field(validation_alias="exact_match")
  subject: StrictStr = Field(validation_alias=AliasPath("doc", "category"), min_length=1)
  options: list[StrictStr] = Field(validation_alias=AliasPath("doc", "options"), min_length=1)
  extracted_answer: Any = Field(validation_alias=AliasPath("filtered_resps", 0))

  def as_row(self) -> dict[str, Any]:
    """Return the question, subject, score and answer checks.

    Use "subject:question_id" as the question ID. Mark answers that are not a
    single letter from A to J, and letters outside the actual answer choices.
    These checks do not replace the saved correctness result.
    """
    # Keep spaces in subject names instead of changing them to match filenames.
    valid_letter = (
      isinstance(self.extracted_answer, str)
      and len(self.extracted_answer) == 1
      and self.extracted_answer in "ABCDEFGHIJ"
    )
    outside_options = (
      valid_letter
      and ord(self.extracted_answer) - ord("A") >= len(self.options)
    )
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
  diagnostic_columns = ("base_correct",)
  question: QuestionIdentifier = Field(validation_alias=AliasPath("doc", "task_id"))
  correct: BinaryScore = Field(validation_alias="pass@1_plus")
  base_correct: BinaryScore = Field(validation_alias="pass@1")

  def as_row(self) -> dict[str, Any]:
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

  Define its folder, the score to read, the expected number of questions,
  and the sample class that reads each JSONL record. Creating these settings
  does not read any files.
  """

  model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
  directory: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
  name: StrictStr = Field(min_length=1)
  task_key: StrictStr = Field(min_length=1)
  primary_metric: StrictStr = Field(min_length=1)
  expected_tasks: int = Field(strict=True, gt=0)
  sample_model: type[ScoredSample]


DEFAULT_BENCHMARKS = (
  BenchmarkSpec(
    directory="humanevalplus",
    name="HumanEval+",
    task_key="humanevalplus",
    primary_metric="pass@1_plus,none",
    expected_tasks=164,
    sample_model=HumanEvalSample,
  ),
  BenchmarkSpec(
    directory="mmlu_pro",
    name="MMLU-Pro",
    task_key="mmlu_pro_pinned",
    primary_metric="exact_match,custom-extract",
    expected_tasks=12032,
    sample_model=MMLUProSample,
  ),
  BenchmarkSpec(
    directory="ifeval",
    name="IFEval",
    task_key="ifeval_pinned",
    primary_metric="prompt_level_strict_acc,none",
    expected_tasks=541,
    sample_model=IFEvalSample,
  ),
  BenchmarkSpec(
    directory="math500",
    name="MATH-500",
    task_key="minerva_math500_pinned",
    primary_metric="math_verify,none",
    expected_tasks=500,
    sample_model=MathSample,
  ),
)


class RunMetadata(BaseModel):
  """The metadata collected for one run.

  Keep the run settings, file paths and saved score. status tells us whether
  we can use the run, and reason explains why we cannot. saved_score_pct is
  the score in percent.

  The full results JSON and timing fields stay available on this object.
  We leave those large dictionaries out of the metadata DataFrame.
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
  result_metadata: dict[str, Any] = Field(default_factory=dict, repr=False)
  timing: dict[str, str] = Field(default_factory=dict, repr=False)


class _ResultManifest(BaseModel):
  """The fields we need from a run's results JSON.

  Read the model settings, task settings and saved scores. The other fields
  are still kept in RunMetadata.result_metadata.
  """
  model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)
  model_name: StrictStr = Field(validation_alias=AliasPath("config", "model_args", "model"))
  config: dict[str, Any]
  configs: dict[str, dict[str, Any]] = Field(min_length=1)
  results: dict[str, dict[str, Any]] = Field(default_factory=dict)
  status: StrictStr | None = None


def _metadata_frame(runs: tuple[RunMetadata, ...]) -> pd.DataFrame:
  """Make a DataFrame with one row per run.

  Include runs we cannot use so their status and reason stay visible. Leave
  out the large results and timing dictionaries. They stay on the run objects.
  This does not read files or change the run records.
  """
  # Keep the full dictionaries on the run objects so the table is easier to read.
  hidden_fields = {"result_metadata", "timing"}
  columns = [name for name in RunMetadata.model_fields if name not in hidden_fields]
  rows = [run.model_dump(exclude=hidden_fields) for run in runs]
  return pd.DataFrame(rows, columns=columns)


@dataclass(frozen=True)
class BenchmarkData:
  """The loaded data for one benchmark.

  runs contains metadata for every run we found, including runs we cannot
  use. evaluated_samples is the DataFrame of samples from completed runs
  that passed the checks. metadata gives us the run records as a DataFrame.
  """
  specification: BenchmarkSpec
  runs: tuple[RunMetadata, ...] = field(repr=False)
  evaluated_samples: pd.DataFrame = field(repr=False)

  @property
  def metadata(self) -> pd.DataFrame:
    """Show this benchmark's run records as a metadata DataFrame.

    Include runs we could not load and their reasons. Build a new table from
    the records already in memory without opening the files again.
    """
    return _metadata_frame(self.runs)


@dataclass(frozen=True)
class CapabilityCollection:
  """The result of loading one campaign.

  metadata gives us one row per run. benchmarks holds the data for each
  benchmark, using names such as "mmlu_pro" and "ifeval". Each benchmark has
  its own evaluated_samples DataFrame.

  These objects keep the loaded data in memory. Accessing their tables does
  not read the files again.
  """
  campaign: str
  results_directory: Path
  benchmarks: dict[str, BenchmarkData] = field(repr=False)

  @property
  def runs(self) -> tuple[RunMetadata, ...]:
    """Return the run records from all benchmarks.

    Include runs we cannot use so we can still inspect their metadata and reasons.
    """
    return tuple(run for benchmark in self.benchmarks.values() for run in benchmark.runs)

  @property
  def metadata(self) -> pd.DataFrame:
    """Show all runs in one metadata DataFrame.

    Each row is one run, not one question. Runs we could not load stay in the
    table with their reasons. Use run_id to join this table to the sample data.
    """
    return _metadata_frame(self.runs)

  @property
  def evaluated_samples(self) -> pd.DataFrame:
    """Put all benchmark sample tables into one DataFrame.

    Create a new combined table each time without reading files again. Columns
    that only belong to one benchmark are missing in the other benchmark rows.
    """
    frames = [benchmark.evaluated_samples for benchmark in self.benchmarks.values()]
    if not frames:
      return pd.DataFrame(columns=SAMPLE_COLUMNS)
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class CapabilityLoader:
  """Read saved benchmark results for use in notebooks.

  Creating a loader only stores the results folder and benchmark settings.
  Call load with a campaign name to read its metadata and evaluated samples.

  Example:
    loader = CapabilityLoader("capability/results")
    collection = loader.load("gemma-2b_001")
  """
  results_directory: Path | str
  benchmarks: tuple[BenchmarkSpec, ...] = DEFAULT_BENCHMARKS

  def load(self, campaign: str) -> CapabilityCollection:
    """Read the metadata and evaluated samples for one campaign.

    campaign is the folder name, for example "gemma-2b_001". Return a
    CapabilityCollection with run metadata and a sample DataFrame per benchmark.
    Runs we cannot use stay in the metadata with a reason, but add no sample rows.
    Missing campaigns or benchmarks give us empty tables.

    Raise FileNotFoundError if the results folder does not exist. Raise ValueError
    for a campaign name containing a path or duplicate benchmark folder settings.
    Each call reads the files again. It does not run benchmarks or change files.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", campaign):
      raise ValueError("campaign must be one directory name, not a path")

    results_directory = Path(self.results_directory).expanduser().resolve()
    
    if not results_directory.is_dir():
      raise FileNotFoundError(results_directory)
     
    # check for duplicate directory names
    directories = [specification.directory for specification in self.benchmarks]
    if len(directories) != len(set(directories)):
      raise ValueError("benchmark directory names must be unique")

    benchmark_tables = {}
    for specification in sorted(self.benchmarks, key=lambda item: item.directory):
      campaign_path = results_directory / specification.directory / campaign
      run_directories = []
      for run_directory in campaign_path.glob("c*/run-*"):
        concurrency_match = re.fullmatch(r"c([1-9]\d*)", run_directory.parent.name)
        repetition_match = re.fullmatch(r"run-([1-9]\d*)", run_directory.name)
        if run_directory.is_dir() and concurrency_match and repetition_match:
          run_directories.append((
            int(concurrency_match[1]), int(repetition_match[1]), run_directory,
          ))

      runs = []
      sample_rows = []
      for concurrency, repetition, run_directory in sorted(run_directories):
        run = RunMetadata(
          run_id=run_directory.relative_to(results_directory).as_posix(),
          campaign=campaign,
          benchmark=specification.name,
          concurrency=concurrency,
          repetition=repetition,
          expected_tasks=specification.expected_tasks,
          run_directory=run_directory,
        )
        rows = self._read_run(run, specification)
        runs.append(run)
        sample_rows.extend(rows)
      columns = [*SAMPLE_COLUMNS, *specification.sample_model.diagnostic_columns]
      benchmark_tables[specification.directory] = BenchmarkData(
        specification=specification,
        runs=tuple(runs),
        evaluated_samples=pd.DataFrame(sample_rows, columns=columns),
      )
    return CapabilityCollection(campaign, results_directory, benchmark_tables)

  def _read_run(self, run: RunMetadata, specification: BenchmarkSpec) -> list[dict[str, Any]]:
    """Read one run and check whether we can use its samples.

    Update run with its metadata, file paths, saved score, status and reason.
    Use specification to find the right files and read their sample fields.
    Check that the run finished, the questions are complete, and the sample
    results agree with the saved score.

    Return the sample rows if everything passes. Otherwise return an empty list
    and keep the reason on run. If one sample is invalid, leave out the whole run
    rather than silently dropping that question. No files are changed.
    """
    result_paths = sorted(run.run_directory.glob("*/results_*.json"))
    if len(result_paths) != 1:
      run.reason = "missing results JSON" if not result_paths else "ambiguous results JSON"
      return []
      
    run.result_path = result_paths[0]
    location = run.result_path.name

    try:
      metadata = json.loads(run.result_path.read_text())
      manifest = _ResultManifest.model_validate(metadata)

      run.result_metadata = metadata
      run.model = manifest.model_name
      
      timing_path = run.run_directory / "date.txt"
      if timing_path.is_file():
        for line in timing_path.read_text().splitlines():
          if line.strip():
            key, separator, value = line.partition("=")
            if not separator:
              raise ValueError("malformed date.txt entry")
            run.timing[key] = value

      # Do not load a run as completed when another saved record says it failed.
      if manifest.status not in (None, "completed"):
        run.reason = f"results status: {manifest.status}"
        return []
      if run.timing.get("status", "completed") != "completed":
        run.reason = "date.txt does not report completion"
        return []
      if run.timing.get("exit_code", "0") not in ("", "0"):
        run.reason = "date.txt reports a nonzero exit code"
        return []
      if manifest.status != "completed" and run.timing.get("status") != "completed":
        run.reason = "completion is unverified"
        return []

      if manifest.config["model_args"]["num_concurrent"] != run.concurrency:
        raise ValueError("recorded concurrency disagrees with the run directory")

      native_score = manifest.results[specification.task_key][specification.primary_metric]
      run.saved_score_pct = 100 * SCORE_FRACTION.validate_python(native_score)
      timestamp = run.result_path.stem.removeprefix("results_")
      run.sample_paths = tuple(sorted(run.result_path.parent.glob(f"samples_*_{timestamp}.jsonl")))
      expected_names = {f"samples_{task_key}_{timestamp}.jsonl" for task_key in manifest.configs}
      if {path.name for path in run.sample_paths} != expected_names:
        run.reason = "missing or unexpected timestamp-matched scored JSONL shards"
        return []

      rows = []
      for sample_path in run.sample_paths:
        with sample_path.open() as sample_stream:
          for line_number, sample_line in enumerate(sample_stream, start=1):
            if not sample_line.strip():
              continue

            location = f"{sample_path.name}:{line_number}"
            sample = specification.sample_model.model_validate_json(sample_line)
            rows.append({
              "run_id": run.run_id,
              "campaign": run.campaign,
              "benchmark": run.benchmark,
              "concurrency": run.concurrency,
              "repetition": run.repetition,
              **sample.as_row(),
            })

      run.scored_tasks = len(rows)
      questions = [row["question"] for row in rows]
      
      if len(rows) != run.expected_tasks or len(set(questions)) != len(questions):
        raise ValueError("task count or unique task IDs do not match the benchmark")
      
      observed_score = sum(row["correct"] for row in rows) / len(rows)
      
      if not isclose(observed_score * 100, run.saved_score_pct, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("stored primary score disagrees with the scored samples")
      
      run.status = "completed"
      
      return rows
    
    except ValidationError as error:
      detail = error.errors(include_input=False, include_url=False)[0]
      field_name = ".".join(str(part) for part in detail["loc"])
      run.reason = f"{location}: invalid field {field_name} ({detail['type']})"
    
    except json.JSONDecodeError:
      run.reason = f"{location}: malformed JSON"
    
    except (OSError, KeyError, TypeError, ValueError) as error:
      if isinstance(error, ValueError):
        run.reason = f"{location}: {error}"
      else:
        run.reason = f"{location}: unreadable artifact or missing required metadata ({type(error).__name__})"
    
    run.status = "invalid"
    return []
