# EvalView Changelog

All notable changes to EvalView (the open-source AI agent testing framework) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **A `max_cost` limit no longer passes on a guessed price.** When a model had no known price, its tokens were priced at a default of $0.25 / $2.00 per million, and the cost check compared that guess with the limit. The check now fails with "Cost not checked: no known price for …". This applies to the HTTP, streaming, CrewAI, Pydantic AI, Cohere and Mistral adapters. Tests without `max_cost`, costs reported by the agent and models with a known price are not affected. Tests with a limit on an unpriced model can now fail; return a cost from the agent or set `model.pricing`.
- The HTTP, CrewAI, Pydantic AI, Cohere and Mistral adapters use `model.pricing` from the config. It was documented, but these adapters ignored it.
- **`evalview expand` works with Anthropic again.** It always called Claude Sonnet 4, which retired on 2026-06-15, so no variations were generated. It now uses the shared Anthropic default. Docs and messages that suggested the retired model are updated too.
- **A skill rubric no longer passes on a score estimated from an unparseable Ollama reply.** When the reply held no valid JSON, the Ollama parser took a number from the text or used 70, which passes the default `min_score` of 70. The rubric now fails with "judge did not return a scored JSON object", following the output-quality rule below. The evaluator still returns a `RubricEvaluation` (`passed=False`, score 0) and does not raise, so callers need no change. Rubric tests that passed on such replies can now fail.
- **An LLM safety check that could not run no longer reports the output as safe.** This applies to every provider. When a test sets `safety.categories` and the judge call failed or its reply was not valid JSON, the result was "Content is safe and appropriate" and the test could pass. A reply without a `flagged` field, such as an unparseable Ollama reply, raised `KeyError`. The result is now not safe and not passed, with severity `unavailable`, and the details name the categories that were not checked. `allow_harmful: true` still passes. An `unavailable` check counts as a failed check: the test fails, it is counted with the failed tests, and the regression history stores `safety_passed` as false. Tests whose safety judge errors can now fail.
- **Statistical mode counts runs that error or time out as failed runs.** `evalview run --runs N` and tests with a `variance` block computed the pass rate from finished runs only, so 8 timeouts and 2 passes out of 10 passed an 80% gate as 2/2. The same test now reports 2/10 and fails. pass@k, pass^k and the flakiness score use the same count. Score, cost and latency statistics still cover only finished runs. The console summary shows the number of errored runs, and the results JSON records `total_runs` and `errored_runs`. Gates that passed while some runs errored can now fail.
- `--max-retries` now retries timeouts, refused connections and HTTP 5xx responses from agents tested through the HTTP and Vercel AI adapters. These errors were wrapped in `AgentConnectionError`, which the retry logic never retried.
- **Invalid output-quality verdicts now raise an evaluation error.** Single-turn and multi-turn evaluations require a numeric judge score from 0 to 100. Missing scores, invalid JSON, and estimates from unparseable Ollama replies can no longer produce a passing verdict. EvalView rechecks older cached replies once because previous versions could store a missing score as zero.
- **Retired Claude 4.5 models are no longer used.** Sonnet 4.5 (retired 2026-11-30) was still the Anthropic adapter's default model, so runs without a configured model failed. The adapter now uses the shared Anthropic default. The `sonnet-4.5` and `opus-4.5` aliases resolve to Claude 4.6; scores judged through these aliases can shift, so refresh affected baselines. Opus 4.5 retires on 2027-01-22. (#288)
- **A configured judge that cannot run now fails the test.** `OutputEvaluator` replaced any failed judge call with a text-matching score of up to 100, and a failed turn in a multi-turn test with 50, so a wrong answer could pass. Both now raise `JudgeUnavailableError` with the cause. This includes network, billing and authentication errors. Use `--no-judge` for deterministic scoring. (#296)
- **Claude judging, chat and `model-check` work with `anthropic` 1.0 and later.** These calls always sent `temperature`, which the SDK no longer accepts and Claude 4.7 and later reject. EvalView now leaves it out when the SDK or the model does not accept it. `model-check` snapshots record the temperature that really applied. (#296)

## [0.9.3] - 2026-11-20

### Fixed

- Documentation links in the PyPI project description open their GitHub targets, including the OpenAI migration, Getting Started, and CI/CD guides.

## [0.9.2] - 2026-11-19

### Changed

- Codex skill tests use the non-interactive CLI and capture JSONL tool activity and final answers.
- Standard Python installs include command telemetry with package version, resolved skill runtime and comparison outcomes. The existing CLI and environment opt-outs apply.

## [0.9.1] - 2026-11-19

### Fixed

- The logo and animated demo now load on the PyPI project page.

## [0.9.0] - 2026-11-19

### Added
- **Score trend slope in `RegressionTracker.get_statistics()`.** The aggregate stats (`avg`/`min`/`max`/`pass_rate`) describe a window but not its direction, so a test that loses a few points every run reports a healthy-looking average right up until it crosses the threshold. `score` now carries a `trend` block — `slope` (score points per run, negative means degrading), `direction` (`improving`/`worsening`/`stable`), `significant`, and `run_count` — computed as an OLS fit over the 10 most recent runs by default. `evalview trends --test <name>` renders it next to the existing score lines, so a test averaging 74.0 across a 68-80 range now also reports `Trend: worsening (-3.00/run over 5 runs)`.
  - The fit uses the shared, public `evalview.core.trends.compute_slope` helper. `statistics.linear_regression` is deliberately not used: it is Python 3.10+ and EvalView supports 3.9.
  - Slopes are classified against a 1.0 point-per-run threshold (`DEFAULT_TREND_THRESHOLD`), matched to the 0-100 score scale, and fewer than three runs (`MIN_TREND_RUNS`) always reports `stable`. `significant` means this magnitude threshold was crossed; it is not a statistical hypothesis test.
  - `evalview check --json` now includes a conservative top-level `trend` summary. If any test has a worsening score trend, `.trend.direction` is `worsening`; per-test details live under `.trend.tests` and each diff's `score_trend` field.
  - Additive only: the existing `score` keys and every other `get_statistics()` field are unchanged. `ScoreTrend` is exported from `evalview.tracking`.

### Changed
- **Separate core CI from paid provider verification.** Core Dogfood runs the non-live suite and local mock-agent flows daily, on PR/main changes, and on manual dispatch without paid API credentials. Live Provider Checks run only after a maintainer dispatches main with `confirm_paid_api=true`; no automatic live schedule or model substitution. Core and live have separate badges, artifacts, and `dogfood-core` / `dogfood-live` issues. The historical #264 incident remains for maintainer review of fresh evidence from both scopes.
- **OpenAI Responses migration.** The Assistants API shut down on August 26, 2026. Both OpenAI adapters (`evalview/adapters/openai_assistants_adapter.py` and `evalview/skills/adapters/openai_assistants_adapter.py`) now use Responses; removed Assistants API calls are gone. The `openai-assistants` adapter name and `AgentType.OPENAI_ASSISTANTS` remain available, but old Assistant definitions must be migrated explicitly. Requires `openai>=1.101.0`; see [migration instructions](docs/OPENAI_MIGRATION.md).
  - Runs are now a single synchronous `responses.create` call — no more thread creation, run polling, or Run Steps fetching. Tool activity is read from the response's typed output items (`function_call`, `code_interpreter_call`, `file_search_call`, ...).
  - Model, `instructions`, and `tools` come from adapter config, or `prompt_id` / `OPENAI_PROMPT_ID` selects a dashboard-managed Prompt. Legacy-only `assistant_id` configurations fail with migration guidance instead of evaluating an unrelated default agent. The interactive assistant auto-creation flow is gone.
  - Custom function requests do not imply execution. Unsupported function execution fails clearly; requested arguments are never reported as files created or commands run. Use the HTTP adapter for an agent that owns a custom tool execution loop.
  - `file_search` now needs explicit vector store ids (a Responses API requirement) — set `OPENAI_VECTOR_STORE_IDS` (comma-separated) or pass a full tool dict.
  - Per-step latency is no longer available (the Responses API doesn't expose per-item timing), so step cost attribution uses the even-split fallback.
  - `examples/openai-assistants/` updated for the new flow; `create_assistant.py` removed.

### Fixed
- Forbidden tool calls now block a release even when the trace matches an approved baseline, the test is quarantined, or the violation occurs during a healing retry.
- Missing suites, missing baselines and failed executions now produce a failing gate. Statistical checks apply the exit policy to every repetition and emit structured JSON.
- Snapshot previews reject `--reset`. A real reset prepares all replacement baselines before replacing the originals.
- OpenAI embedding comparisons now require explicit consent through project settings, the CLI or the Python API. An explicit disable overrides project settings.
- **Pricing display for catalog-only models.** Models recognized by the bundled `llm-prices` catalog now show input/output rates in judge usage summaries even when absent from EvalView's fallback table. Unknown models still omit pricing text instead of presenting default estimates as known rates.
- **`evalview mcp serve` no longer exits on a bad tool argument.** A wrong-typed or null argument (for example `create_test {"name": 5}` or `"arguments": null`) raised inside the request handler and ended the stdio loop, so every later request went unanswered. A tool that raises now returns an `isError: true` result, non-object `arguments` are rejected the same way, and any other handler exception becomes a JSON-RPC `-32603` error on that request id. The server keeps serving.
- **MCP `create_test` writes test files that load.** A call with only the required `name` and `query` wrote an empty `expected:` block, which the loader rejects. A quote, colon or newline in a value broke the YAML or could add keys to it. A name like `../x` wrote outside `test_path`, and a single string for a list field was split into characters. The tool now type-checks its arguments, builds the file with `yaml.safe_dump` (ASCII-only, so it reads the same in any locale encoding), validates it against the `TestCase` model before writing, and accepts a single string as a one-item list. It rejects names the loader would skip as config files (`config`), never overwrites or follows an existing file or symlink, keeps fractional `min_score` values instead of truncating them, and treats `min_score: null` as the default 70.
- **MCP tool errors are flagged as errors.** Missing or invalid arguments, unknown tools, a missing `evalview` binary, command timeouts and failed reports now return `isError: true`; before, only exceptions did. "Unknown tool" no longer depends on `evalview` being on `PATH`. Requests without a string `method` get JSON-RPC `-32600`, non-object `params` get `-32602`, and only a null `arguments` is treated as `{}` (an empty list is rejected). Lines that aren't a JSON object have no id to reply to, so they are logged to stderr instead of being dropped silently. Invalid UTF-8 and JSON nested too deeply to parse no longer stop the server, and stdin is read as UTF-8 on every platform. A `tools/call` sent without an id (a notification) is no longer run or answered with `"id": null`. `validate_skill`, `generate_skill_tests` and `run_skill_test` now reject a missing path instead of running on the current directory, and `run_check` treats a single `tag` string as one tag instead of one per character.
- **OpenAI configuration parity:** SDK adapters no longer require a fake HTTP endpoint. Model, instructions, tools, and Prompt settings reach `run`, `snapshot`, `check`, and the adapter factory. Explicit empty tools disable defaults; Prompt models remain in control unless explicitly overridden. Multi-turn execution preserves supplied user/assistant history.
- **Truthful dogfood status:** failed or incomplete required checks fail their workflow after logs and reports are collected. The manual live preflight identifies missing credentials and exhausted quota without presenting them as agent regressions; each scoped rolling issue closes only after a complete successful run in that scope. Core success does not assert live-provider health or resolve legacy incident #264.
- **Dogfood trace integrity:** illustrative commands no longer execute implicitly. The harness runs only approved local commands without a shell, isolates their working directory, and grounds the final answer in recorded results. Provider failures propagate as service errors. Chat SDK clients and streams close within their event loop.
- **Release integrity:** publishing validates release tags against source, runtime, and registry versions, checks release notes and built artifacts, and smoke-tests the installed wheel. Duplicate uploads no longer silently succeed.
- **Documentation:** repaired three broken relative links and added a CI link check, a prominent OpenAI migration notice, an operational dogfood triage guide, a release checklist, and links to the project's origin story.

## [0.8.1] - 2026-07-26

### Added
- **PEP 561 `py.typed` marker**: the package now ships its inline type annotations, so `mypy`/`pyright` type-check code that imports `evalview` (e.g. `from evalview import gate`) instead of treating it as untyped.
- **`evalview check --watch`**: re-runs the check on every file change, so the `snapshot` / `check` loop you already know gains a watch mode without reaching for a third command. Delegates to the same watcher as `evalview watch`. Supports `TEST_PATH`, `--test`, `--fail-on`, `--strict`, and `--no-judge`; combining it with one-shot options (`--json`, `--report`, `--heal`, …) is a loud error rather than a silently dropped flag.

### Fixed
- **`evalview watch` never re-ran on file change.** The watch loop runs under `asyncio.run()`, but a triggered check called the synchronous `gate()`, which calls `asyncio.run()` again — so every save failed with `asyncio.run() cannot be called from a running event loop`, rendered as a red `Check failed:` line. The startup banner and the initial check both succeeded, which is why this looked healthy. Triggered checks now go through `gate_async()`. Affected every release since watch mode shipped in 0.5.5.
- **Skill test suites broke directory loading.** `load_from_directory` recurses, so a skill suite in a subdirectory (`evalview skill` territory, identified by its `skill:` key) was parsed as a plain test case and failed the whole load. This broke `evalview check demo-tests` — a directory shipped with the package — with three Pydantic errors. Skill suites are now skipped.
- **Test-case load errors now name the file.** A malformed file in a directory of many previously reported a bare `3 validation errors for TestCase` with nothing to grep for; the path is now included. Note: `TestCaseLoader.load_from_directory` now raises `ValueError` wrapping the underlying pydantic `ValidationError`. Since `ValidationError` subclasses `ValueError`, `except ValueError` callers are unaffected; anything catching `ValidationError` specifically should widen to `ValueError`.
- Bumped the GitHub Action pin in README and `docs/CI_CD.md` from `v0.8.0` to `v0.8.1`.
- Synced stale version strings: `evalview.__version__` (was 0.7.0) and the MCP registry `server.json` (was 0.6.1) now match the released version.

## [0.8.0] - 2026-05-15

### Added
- **Record/replay cassettes for `evalview simulate`** (#228) — capture
  real tool calls once, replay deterministically forever. Closes the
  reproducibility gap where reproducing "agent saw X, called Y, got Z"
  required hitting live services again. Cassettes live at
  `.evalview/cassettes/<test>.json`, are versioned for forward compat,
  and use per-tool sequential matching so inter-tool ordering drift
  doesn't break replay. New flags: `--record`, `--replay`,
  `--cassette-dir`. Declarative `mocks:` still take precedence so a
  single recording can be overridden without re-recording the whole
  run. See `docs/SIMULATE.md#record--replay-cassettes`.
- **Adapter capability check for simulation** (#228) — `Simulator` now
  detects when an adapter has no tool interception seam (no
  `tool_executor` attribute, no `install_mock_interceptor`) and
  fails fast under `--record` / `--replay` / `mocks.strict=true`
  instead of silently letting the run hit live services. Lenient
  mode logs a warning unless `--allow-live` is set.
  `SimulationResult.adapter_capability` records the truth so JSON/CI
  consumers can see whether interception was actually possible. See
  `docs/design/loud-skip-warning.md`.
- **Cron syntax for `evalview monitor --schedule`** (#224) — accept
  five-field cron expressions alongside `--interval` for non-uniform
  cadences (e.g. weekdays-only, business-hours-only). Backed by
  `croniter` via the new `schedule` optional extra:
  `pip install evalview[schedule]`. The monitor dashboard now reports
  the active cadence — interval or cron — for parity with how the run
  is actually scheduled (#227).

### Changed
- **`uv.lock` synced with `pyproject.toml`** (#230) — lockfile drift
  from the 0.5.3 → 0.7.1 bump and the new `schedule` extra is now
  resolved. Runtime deps `jinja2`, `jsonschema`, and `tomli` are
  pinned in the locked core set.

## [0.7.1] - 2026-05-02

### Added
- **TOML test cases** — `TestCaseLoader` now understands `.toml` alongside
  `.yaml`/`.yml` (#209). Same schema, different on-disk encoding for teams
  that already author config in TOML (`pyproject.toml`-style). Uses stdlib
  `tomllib` on Python 3.11+ and falls back to `tomli` on 3.9/3.10. Example
  in `examples/test_case_toml.toml`.
- **CSV log import** — `evalview generate --from-log` now accepts CSV
  alongside JSONL, OpenAI, and EvalView capture formats (#216). Header row
  identifies columns, with aliases matching the JSONL parser
  (`query`/`input`/`prompt`/...). Tool cells accept JSON list,
  comma-, semicolon-, or pipe-separated forms. Example fixture and README
  under `examples/log-import/`.

### Removed
- **`evalview quickstart`** — the deprecated compatibility shim has been
  removed. Use `evalview demo` to see a regression caught in 30 seconds, or
  `evalview init` to set up a real project. Trims ~400 lines of legacy code
  from `init_cmd.py`.
- **`requirements.txt`** — removed in favor of `pyproject.toml` + `uv.lock`
  as the single source of truth. The file had drifted (missing
  `prompt_toolkit`, `jsonschema`) and was not consumed by CI, Docker, or the
  installer. To regenerate a flat list locally: `uv export --no-hashes`.

### Changed
- **Chat-mode command validator now derives its allowlist from the Click
  registry** instead of a hand-maintained set in `evalview/chat.py`. New
  CLI commands and flags are picked up automatically — the validator can
  no longer drift out of sync after a rename.
- **`evalview inspect` is now an alias for `evalview visualize`.** The two
  commands had largely overlapping functionality — `visualize` is a
  superset of `inspect` (same single-run HTML report flow, plus
  `--compare` for side-by-side multi-run comparison). `inspect` is kept
  as a hidden deprecation alias that emits a warning and forwards to
  `visualize`.
- **`evalview view`** is no longer hidden — surfaced under the "Inspect &
  Visualize" section of `evalview --help`. It's a terminal-based trace
  inspector with prompt/completion/LLM-only/tools-only filters.
- **Daily dogfood workflow** now updates a single rolling issue instead of
  filing a new "🐕 Dogfood failed" issue every day a check fails. The issue
  auto-closes when dogfood goes green again. Existing per-day failure issues
  were closed as superseded.
- **Public type for `parse_csv`'s `warn` callback** is now
  `Optional[Callable[[str], None]]` instead of `Any` (#221), so misuse is
  caught at the call site by mypy.

### Docs
- **`docs/README.md` index expanded** — added entries for `RATIONALE.md`,
  `SIMULATE.md`, `MODEL_CHECK.md`, `CLOUD.md`, `AGENTS.md`, and the
  `agent-recipes/` directory under new "Specialized Commands" and
  "Contributing" sections.
- **`demo/`, `demo-agent/`, and `demo-tests/` each got a README** that
  explains the directory's role and cross-links the other two so the
  three "demo" prefixes don't read as fragmented.
- **`AGENT_INSTRUCTIONS.md` → `AGENTS.md`** rename (#219), and the
  `guides/` directory moved under `docs/` so it's colocated with the rest
  of the docs index. All internal references updated.

### Internal
- **Four 1k+ files split** into focused submodules following the PR #202
  pattern (#215): `evalview/test_generation.py` (1638 → 1090),
  `evalview/reporters/html_reporter.py` (1580 → 636),
  `evalview/reporters/console_reporter.py` (1303 → 842), and
  `evalview/commands/run/_cmd.py` (1160 → 837). Mixin classes use
  `TYPE_CHECKING`-only `_ParentProtocol` forward declarations so cross-mixin
  attribute access type-checks under `mypy --strict`. Behavior unchanged.
- **Root-directory polish pass** (#218): `.DS_Store` ignored recursively,
  `.aider*` glob added, heavy media patterns ignored, stale references
  (`install.sh` → `scripts/install.sh`) corrected. 39 tracked root entries
  after the pass.

### Fixed
- **Lint-clean main** — drop unused `asyncio` and `sys` imports left over
  in `init_cmd.py` after the quickstart removal, which broke the
  `Lint & Type Check` job on `main`.
- **Hermetic test suite** — `git clone && make test` now goes green on
  first run with no environment setup beyond `uv`. Specifically:
    - New `requires_api_key` pytest marker that auto-skips
      LLM-provider-bound tests when no `OPENAI_API_KEY` /
      `ANTHROPIC_API_KEY` is set, with a clear skip reason.
    - `test_current_git_sha_in_a_fresh_git_repo` now passes
      `commit.gpgsign=false` inline so it works in environments that
      enforce signing globally.
    - `test_dogfood_e2e.py` mock-agent fixture skips with a helpful
      message ("install dev extras: `uv sync --all-extras`") instead of
      erroring when `fastapi`/`uvicorn` aren't installed.
    - `make test` now runs `uv sync --all-extras` first so dev deps
      are guaranteed present before pytest.

## [0.7.0] - 2026-04-23

### Added
- **Aider CLI adapter** (`aider`) — drive the Aider coding assistant as an
  EvalView adapter. Resolves the binary from `AIDER_PATH` (or `PATH`),
  captures tool calls and diffs, and ships with a narrow deterministic
  test set to keep Aider-specific flake off the regression path.
- **Autopr loop** — closes the prod-incident → regression-test → PR loop
  (#172). When the monitor catches a regression in production traffic,
  EvalView now drafts the corresponding regression test, opens a PR, and
  wires the incident context into the PR body.
- **Flake quarantine** — known-flaky tests no longer block CI. Quarantined
  tests still run and record results, but are excluded from the pass/fail
  gate. Per-test `flaky_count` tracking surfaces candidates for
  quarantine, and governance metadata (`blessed_by`, `expires_at`) keeps
  the quarantine list honest.
- **Release verdict layer + `evalview since`** — a graded release verdict
  (ship / ship-with-caveats / hold) that aggregates regressions, drift,
  and quarantine state. `evalview since <ref>` produces a one-screen
  brief of everything that changed between two points, aligned to the
  verdict.
- **`evalview progress` / `drift` / `slack-digest`** — new investigative
  commands. `progress` shows per-test trajectory over recent runs,
  `drift` produces a graded drift verdict with confidence banding,
  `slack-digest` renders the verdict + top regressions as a Slack-ready
  markdown block.
- **Noise confirmation gate + strict bypass** (#166) — `evalview monitor`
  now requires two consecutive failing cycles before creating an
  incident, collapses related failures into a single incident, and
  exposes a public noise metric. `--strict` bypasses the gate for
  deploy-blocking checks.
- **Slow-agent warning** (#171, #175) — surfaces wall-clock latency
  regressions in the check output and in the snapshot path, using real
  elapsed time rather than reported timings.
- **Observability modules** (#179) — per-test trust score, tool-loop
  detector, stall detector, brittle-recovery signal, and benchmark
  gaming checks. Surfaced in the check output as "Observability
  Signals".
- **Improvement recommendation engine** — scans recent failures and
  drift data to generate prioritized recommendations (stabilize-this-
  test / tighten-this-threshold / add-this-check) shown at the end of
  `evalview check`.
- **Simulation harness + decision-rationale capture (schema v2)** (#188)
  — new harness for running scripted multi-turn agent scenarios, plus a
  versioned decision-rationale schema so reasons behind pass/fail/skip
  are machine-readable.
- **`evalview snapshot --json`** (#182, #186) — machine-readable snapshot
  output for CI pipelines, hardened against edge cases (missing
  goldens, partial failures, non-UTF8 tool output).
- **`evalview check --explain`** — deep trace narrative analysis that
  explains *why* a test changed, not just *what* changed. Turns a tool
  diff into a plain-English root-cause hypothesis.
- **Token cost breakdown in `evalview check`** (#185) — check output now
  aggregates input / output / cached tokens and total cost across all
  tests, with a colored delta vs baseline. Also exposed in the
  `--json` payload under `summary.token_usage`, `summary.total_cost`,
  `summary.baseline_token_usage`, and `summary.token_delta_pct`.
- **Skill-doctor: exclude disable-model-invocation skills from char
  budget** (#177) — skills flagged as non-invokable no longer count
  toward the skill-doctor character budget.

### Changed
- Observability stack production-hardened (#179 follow-ups): tightened
  type boundaries, removed dead imports, consistent naming across the
  anomaly / trust / gaming signal families.
- **`.gitignore`** now excludes generated EvalView artifacts
  (`.evalview/*.html`, `.evalview/badge.json`, `.evalview/healing/`)
  (#189). Previously-tracked copies were removed with `git rm --cached`
  so they stop appearing in diffs.

### Fixed
- Dogfood tests 01 and 02: added `expected.tools: [evalview_cli]` and
  bumped `max_latency` from 30000ms to 180000ms to match tests 03/04
  and CI LLM round-trip reality (#192).
- Dogfood monitor smoke test accepts SIGTERM (exit 143) as a clean
  shutdown, and test 04 thresholds loosened for CI variance.
- Snapshot `--json` hardened for CI consumers (#186): stable key
  ordering, UTF-8 enforcement, explicit schema version.
- Monitor `incidents_path` mypy narrowing (#173).
- Slack digest + progress: resolved 7 Type Check CI failures (#170).
- Noise: strict-bucket leak (incidents leaking past the strict gate),
  digest markdown escape, doc drift in the monitor reference.
- Mypy: `Optional[dict]` narrowing via direct `is not None` checks
  replaces unsafe `.get()` chains.
- Skill-doctor: dropped a redundant `-r` flag that tripped a Click 8.1
  boolean-flag quirk.

### Docs
- README: surfaced `evalview since` and the verdict panel in the hero
  path.
- README: documented the investigative loop (progress / drift /
  slack-digest / quarantine) (#164).
- README: confirmation gate and `--strict` bypass explained in the
  Production Monitoring section (#167, #168).
- CLI docs: added `evalview monitor` reference and wired monitor into
  dogfood CI (#169).

## [0.6.2] - 2026-04-11

### Added
- **`evalview model-check`** — new command that detects silent drift in
  closed-weight models (Anthropic in v1; OpenAI/Mistral/Cohere in v1.1)
  by running a small structural canary suite directly against the
  provider. Two-anchor comparison (reference + previous), dry-run cost
  estimation, honest per-provider fingerprint strength labeling, custom
  suites via `--suite`, suite-hash enforcement for rotation safety,
  pinned `temperature=0.0`/`top_p=1.0` for stable drift signal. See
  `docs/MODEL_CHECK.md`.
- Bundled canary suite (`evalview/benchmarks/canary/suite.v1.public.yaml`):
  15 structural prompts across four scorer families (tool choice,
  JSON schema, refusal, exact match). Versioned, hash-pinned, and
  rotated via a held-out companion suite.
- `DriftKind` + `DriftConfidence` enums (`core/drift_kind.py`) — unified
  drift taxonomy orthogonal to `DiffStatus`. Reserved values for
  MCP contract drift so the planned P0 roadmap item does not refactor
  the taxonomy again.
- `core/model_snapshots.py` — timestamped snapshot store with auto-pin
  first-run reference, hash-enforced compatibility checks, and
  automatic pruning to the last 50 snapshots per model.
- `core/model_check_scoring.py` — pure-function structural scorers
  (`tool_choice`, `json_schema`, `refusal`, `exact_match`). No LLM
  judge dependency, no calibration requirement.
- `core/canary_suite.py` — loader and content hasher for canary YAMLs.
- `anthropic` adapter is now registered in `core/adapter_factory.py`
  so it can be driven from config or `evalview model-check`.
- New tests: 80 net new tests covering the snapshot store (16),
  structural scorers (29), canary suite loader (13), and command
  integration (22) — all against mocked providers, no real API
  calls in CI.
- `core/model_provider_runner.py` — provider-call helper that bypasses
  the agentic adapter abstraction. Pure single-shot completions with
  pinned sampling, real token counts, and per-provider fingerprint
  capture. Adding a new provider is one new branch.

### Changed
- `TraceDiff` gains two optional fields: `drift_kind` and
  `drift_confidence`. Both default to `None`; existing callers are
  unaffected.
- `REFUSAL_PATTERNS` promoted to a public constant in
  `evalview/test_generation.py` so the model-check scorers can reuse
  the single source of truth without duplication. The legacy
  `_REFUSAL_PATTERNS` name is kept as an alias.

## [0.6.1] - 2026-03-29

### Added
- **Full MCP feature parity** — all CLI flags now exposed via MCP: heal, strict, ai_root_cause, statistical, auto_variant, budget, dry_run, tag, fail_on, timeout, report, judge on run_check; variant, preview, reset on run_snapshot; new compare_agents and replay tools
- **MCP server regression tests** — 33 test cases covering protocol, schema contracts, flag wiring, routing, timeouts, and error handling

### Fixed
- MCP run_check subprocess path now forces `--json` for stable response contract
- MCP server sets `CI=1` to prevent `--report` from opening browser
- MCP replay timeout increased from 30s to 120s
- MCP subprocess calls use `stdin=DEVNULL` to prevent hangs

## [0.6.0] - 2026-03-27

### Added
- **Auto-heal engine** — `evalview check --heal` automatically retries flaky tests, distinguishes non-determinism from real regressions, and self-heals output drift
- **Model change detection** — detects when the underlying model has changed and adjusts evaluation accordingly

## [0.5.5] - 2026-03-25

### Added
- **`evalview watch`** — file watcher that re-runs regression checks on every save with live scorecard dashboard, debounce, directory exclusions, and `--quick` mode ($0, sub-second)
- **`evalview badge`** — generate shields.io-compatible status badge JSON; auto-updates on every `evalview check`
- **`evalview monitor --dashboard`** — live-updating Rich terminal dashboard with per-test status, history dots, cycle count, uptime, cost tracking, and Slack alert count
- **Native Pydantic AI adapter** (`pydantic-ai`) — runs `agent.run()` in-process, extracts tool calls from typed `ModelResponse`/`ToolCallPart` messages, captures usage from `result.usage()`
- **Native CrewAI adapter** (`crewai-native`) — runs `crew.kickoff()` in-process, captures tool calls via event bus (`ToolUsageFinishedEvent`) with exact args, output, agent role, and timing
- **Assertion wizard** — `evalview capture` now analyzes captured traffic and suggests smart assertions (tool sequence, required tools, latency, quality score) automatically
- **Auto-variant discovery** — `evalview check --statistical N --auto-variant` runs tests N times, clusters execution paths, and saves distinct valid paths as golden variants
- **Budget circuit breaker** — `evalview check --budget 0.50` enforces spend limits mid-execution with per-test cost breakdown; remaining tests skipped when limit hit
- **Smart eval profiles** — `evalview init` auto-detects agent type (chat, tool-use, multi-step, RAG, coding) and pre-configures evaluators, thresholds, and assertions
- **Python API** — `gate()`, `gate_async()`, `gate_or_revert()` for programmatic regression checks; used by watch mode, MCP server, and OpenClaw integration
- **OpenClaw integration** — `evalview openclaw install` and `evalview openclaw check` for autonomous agent loops with `check_and_decide()` and `gate_or_revert()` helpers
- **curl installer** — `curl -fsSL .../install.sh | bash` for zero-friction onboarding
- **GitHub Action improvements** — auto PR comments, artifact uploads, version pinning, job summary — all in one step

### Changed
- README rewritten for conversion: pain-first positioning, "Playwright for AI agents" analogy, tighter quickstart, promoted CI/watch/multi-turn sections
- HTML report: Health Gauge and Score Per Test now display side by side when no trend data available
- MCP server rewired to use `gate()` API instead of subprocess

### Fixed
- Check command test mocks updated for `budget_tracker` parameter
- Badge command mypy type errors resolved

### Documentation
- CrewAI integration guide with multi-agent and safety test examples
- Pydantic AI integration guide with FastAPI wrapper and comparison to pydantic_evals
- OpenClaw walkthrough with prompt optimizer example
- 26 community issues created (8 good-first-issue, 15 help-wanted, 3 feature requests)
- GitHub Actions example simplified to 6-line workflow

## [0.5.1] - 2026-03-13

### Added
- **`evalview generate`** — draft test suite generation from agent probing or log imports, with approval gating and CI review flow
- **Approval workflow** — generated tests require explicit approval before becoming baselines
- **CI review comments** — `evalview ci comment` posts generation reports on PRs

### Fixed
- Python 3.9 compatibility: replaced `datetime.UTC` with `timezone.utc`
- Mypy type errors in generate command and test generation module
- Codebase refactor and cleanup across 71 files

## [0.5.0] - 2026-03-12

### Added
- **`evalview monitor`** — continuous regression detection for production. Runs `evalview check` in a loop with configurable interval, graceful Ctrl+C shutdown, and cumulative cost tracking
- **Slack alerts** — webhook notifications on new regressions with smart dedup (no re-alerts on persistent failures) and recovery notifications when issues are resolved
- **`--history` flag** — append each monitor cycle's results to a JSONL file for trend analysis and dashboards (community contribution by @clawtom)
- **`--csv` flag for check** — export check results to CSV (community contribution by @muhammadrashid4587)
- **`--timeout` flag for check** — configurable per-test timeout with validation (community contribution by @zamadye)
- **Better error messages** — human-friendly connection failure messages with actionable guidance (community contribution by @passionworkeer)
- **Monitor config** — `MonitorConfig` model with validation, configurable via CLI flags, `config.yaml`, or `EVALVIEW_SLACK_WEBHOOK` env var
- **Playful monitor messages** — rotating start, cycle, and success messages to prevent repetition fatigue
- **Deployment docs** — nohup, systemd, and Docker examples for running monitor as a background service

### Fixed
- Severity comparison bug in JSONL history — was using fail_on filter instead of actual pass/fail counts
- DiffStatus comparisons now use type-safe enum comparison instead of fragile string matching
- Mypy type error in CSV export
- Redundant config loading in monitor loop eliminated

### Changed
- Extracted `_parse_fail_statuses` shared utility for consistent fail_on parsing across check and monitor commands
- Monitor loop receives config from CLI handler instead of loading it twice

### Community
- 4 community PRs merged in this release — thank you @clawtom, @muhammadrashid4587, @zamadye, and @passionworkeer!

## [0.4.1] - 2026-03-09

### Added
- **Mistral adapter** — direct Mistral API support via `pip install evalview[mistral]`
- **PII evaluator** — opt-in detection for emails, phones, SSNs, credit cards, addresses (with Luhn validation)
- **Multi-turn HTML reports** — Mermaid sequence diagrams showing conversation turns with tool calls

### Fixed
- GitHub Action security: replaced `eval $CMD` with bash arrays, moved inputs to env vars
- Mermaid diagram rendering: fixed autoescape breaking arrows, sanitized user content
- Multi-turn step tracing: annotated steps with `turn_index` and `turn_query`

### Changed
- README hero section rewritten for clarity — logo, sequence diagram hero, data flow explanation
- Model version examples updated to Claude 4.5/4.6

## [0.4.0] - 2026-03-05

### Added

#### Multi-Turn Conversation Testing
- **`turns:` YAML field** — replace `input` with a `turns` list to test stateful, multi-step conversations
- **`ConversationTurn` model** — each turn has `query`, optional `expected`, and optional `context`
- **Automatic history injection** — accumulated `conversation_history` is passed in each turn's context so agents can track context across turns
- **Per-turn `expected` assertions** — tool checks and output assertions scoped to each turn
- **Merged trace** — all turns' tool calls, costs, and latency are summed into a single `ExecutionTrace` for evaluation
- **Backward compatibility** — `input` is auto-populated from the first turn so all downstream code works unchanged

#### A/B Endpoint Comparison
- **`evalview compare` command** — run the same test suite against two endpoints simultaneously
- **Per-test verdict table** — `improved` / `degraded` / `same` with score delta for each test
- **Overall verdict panel** — production-ready guidance (promote / caution / investigate)
- **`--label-v1` / `--label-v2`** — human-readable labels appear in output and report filenames
- **`--no-judge`** — skip LLM judge for fast, cost-free deterministic comparison
- **`--no-open`** — suppress auto-opening HTML report (CI-friendly)

#### Cloud Baseline Sync
- **`evalview login`** — OAuth-based authentication, opens browser for sign-in
- **`evalview logout`** — clear local credentials
- **`evalview whoami`** — show currently authenticated user
- **Silent push after snapshot** — golden baselines automatically sync to cloud after every `evalview snapshot`
- **Silent pull before check** — remote baselines pulled before every `evalview check` so teammates always compare against the team baseline

#### evalview capture
- **HTTP proxy recorder** — `evalview capture --agent <url>` starts a proxy on `:8091` that records real agent traffic as test YAML files
- **Zero-config** — point your app at the proxy, use it normally, Ctrl-C to stop; test files are written automatically
- **Custom port** — `--port 8092` for non-default proxy ports
- **Best-practice onboarding** — capture is now the first recommended step for new projects

#### Silent Regression Detection
- **Model fingerprinting** — captures model version at snapshot time; alerts when provider silently swaps the model behind the same API name
- **Gradual drift detection** — OLS regression over a 10-check window catches slow similarity decline that single-threshold checks miss
- **Semantic diff** — `--semantic-diff` uses OpenAI embeddings to score outputs by meaning, not character-level similarity

#### Git Hook Integration
- **`evalview install-hooks`** — injects `evalview check` into your repo's pre-push (or pre-commit) hook; automatic regression blocking with zero CI config
- **`evalview uninstall-hooks`** — cleanly removes installed hooks

#### Auto-Open HTML Report
- Every `evalview run` automatically opens the interactive HTML report in your browser
- `--no-open` flag suppresses this for CI pipelines

#### evalview init Improvements
- **Auto-detect agent endpoint** — probes common ports to find your running agent automatically
- **Auto-generate test cases** — probes the agent with representative queries to create a starter test suite
- **Context-aware completion panel** — shows detected agent URL, model, and generated test count

#### Test Quality Gating
- **Quality score per test** — generated tests are scored before execution; low-quality tests are skipped with a warning rather than polluting agent scores
- **Quality hints** — when tests look like the problem (not the agent), EvalView says so clearly

### Fixed
- **Mermaid parameter display** — `offset=0, limit=10` now renders correctly (was `offset0 limit10`)
- **Duplicate banner in demo** — `evalview demo` no longer shows the banner twice
- **Cloud sync noise** — "Cloud sync skipped (offline?)" suppressed during demo mode
- **mypy errors** — `TestCase.input` restored as required field using a `mode="before"` validator; fixes 13 call-site errors across 4 files
- **False REGRESSION on identical output** — judge score variance on identical output no longer triggers a regression
- **Zero/negative thresholds** — `CostEvaluator` and `LatencyEvaluator` now handle 0 and negative threshold values correctly
- **Agent endpoint detection** — checks for `output` field in POST response, not just HTTP 200

### Community
- Pydantic field validation for `TestCase` model (#54 by @illbeurs)
- Edge test cases for `CostEvaluator` and `LatencyEvaluator` (#55 by @illbeurs)
- `health_check()` method on `OllamaAdapter` (#57 by @gauravxthakur)
- `ConsoleReporter` docstrings (#56 by @gauravxthakur)

---

## [0.3.2] - 2026-02-27

### Added
- **DeepSeek provider** — DeepSeek is now a first-class LLM judge provider alongside OpenAI and Anthropic
- **Glama MCP registry** — EvalView MCP server listed on Glama (`glama.json` + `Dockerfile`)

### Fixed
- Custom runner + MCP timeout handling for OAuth-authenticated users
- Nested Claude auth failure in `claude-code` adapter
- Graceful LLM fallback when primary provider is unavailable

---

## [0.3.1] - 2026-02-25

### Added

#### Visual Reports
- **Glassmorphism HTML reports** — interactive reports with Plotly charts, Mermaid sequence diagrams, cost-per-query table, and full query/response in trace view
- **`evalview inspect`** — open an HTML report from any result file
- **`generate_visual_report` MCP tool** — generate reports inline from Claude Code

#### Safety & Forensics
- **`forbidden_tools` safety contracts** — declare tools that must never be called; any violation is an immediate hard-fail (score 0, no partial credit)
- **HTML trace replay** — step-by-step replay of every LLM call and tool invocation with exact prompt, completion, tokens, and parameters

#### LLM Judge Caching
- **Judge response cache** — cache LLM judge responses during repeated test runs; ~80% fewer API calls in statistical mode
- Stored in `.evalview/.judge_cache.db` (SQLite)

#### Skills Testing
- **15-template pattern library** — `evalview add <pattern>` copies ready-made YAML patterns to your project
- **Personalized init wizard** — `evalview init --wizard` generates a config and first test tailored to your agent in 3 questions
- **Provider-agnostic skill tests** — run skill tests against Anthropic, OpenAI, DeepSeek, or any OpenAI-compatible API
- **OpenClaw adapter** — support for AgentSkills/SKILL.md testing
- **Security evaluator** — deterministic security checks in skill evaluation

### Fixed
- Resolved all mypy type errors in `skills/runner.py` and `visualization/generators.py`
- `--no-judge` flag and fail-fast API key validation on `evalview run`
- EvalView banner now shown on demo, run, and snapshot commands

---

## [0.3.0] - 2026-02-20

### Added

#### Claude Code MCP Integration
- **MCP server** — EvalView runs as an MCP server inside Claude Code
- **Skill testing tools** — `validate_skill`, `generate_skill_tests`, `run_skill_test` available as MCP tools
- **`create_test` MCP tool** — generate test cases from natural language without writing YAML

#### evalview demo
- **Live regression demo** — `evalview demo` runs a self-contained ~30-second regression demonstration with no setup required
- Customer support scenario with intentional regression injection and recovery

#### Agent Discovery
- **Early unreachable-agent detection** — connectivity check before any test output; clear onboarding guide shown when no agent is found
- **Agent endpoint shown in run output** — always visible which endpoint is under test

#### Telemetry & Observability
- Readable event names, person identification, session duration tracking
- Dev-mode filter to exclude local development runs

### Fixed
- Tool names shown in diff output
- Pluralization in check output
- Demo mode no longer shows "coming soon" noise

## [0.2.4] - 2026-02-01

### Added

#### Agent-Based Skill Testing
- **Real agent execution**: Test skills through Claude Code CLI instead of just system prompts
- **Six agent adapters**: claude-code (primary), codex, langgraph, crewai, openai-assistants, custom
- **Two-phase evaluation**: Deterministic checks (Phase 1) + LLM rubric scoring (Phase 2)
- **Test categories**: explicit, implicit, contextual, negative (following OpenAI eval guidelines)

#### Phase 1 Deterministic Checks
- Tool checks: `tool_calls_contain`, `tool_calls_not_contain`, `tool_sequence`
- File checks: `files_created`, `files_modified`, `file_contains`, `file_not_contains`
- Command checks: `commands_ran`, `commands_not_ran`, `command_count_max`
- Output checks: `output_contains`, `output_not_contains`
- Token budget: `max_input_tokens`, `max_output_tokens`, `max_total_tokens`
- Build verification: `build_must_pass` - commands that must exit with code 0
- Smoke tests: `smoke_tests` with command/url/expected_output support
- Repository cleanliness: `git_clean` - verify no uncommitted changes
- Security checks: `no_sudo`, `forbidden_patterns`, `no_network_external`

#### CLI Enhancements
- `evalview skill test tests.yaml --agent claude-code` - run with real agents
- `--trace ./traces/` - capture JSONL traces for debugging
- `--no-rubric` - skip Phase 2 rubric evaluation
- `--cwd` and `--max-turns` options

#### Chat Mode Integration
- `/skill` slash command for interactive skill testing
- `/skill test`, `/skill validate`, `/skill list`, `/skill doctor` subcommands
- Comprehensive skill testing documentation in chat assistant

### Fixed
- Stream-JSON parsing for Claude Code CLI output
- Negative test evaluation logic for `should_trigger: false` tests
- Type safety in adapter and runner (mypy compliance)

## [0.2.3] - 2026-01-25

### Added

#### CLI Statistical Mode Flags
- **`--runs N` flag**: Run each test N times for statistical evaluation (2-100)
  - Enables pass@k reliability metrics without modifying YAML files
  - Overrides per-test variance configuration
- **`--pass-rate` flag**: Set required pass rate for `--runs` mode (default: 0.8)
- **`--difficulty` filter**: Filter tests by difficulty level (`trivial`, `easy`, `medium`, `hard`, `expert`)

#### Difficulty Levels for Test Cases
- **New `difficulty` field** on test cases: `trivial`, `easy`, `medium`, `hard`, `expert`
- Enables benchmark stratification and capability profiling
- Console reporter shows difficulty column and breakdown by difficulty level
- Filter tests by difficulty: `evalview run --difficulty hard`

#### Partial Credit for Sequence Evaluation
- **`progress_score` field** on SequenceEvaluation (0.0 to 1.0)
- Sequence scoring now uses partial credit instead of binary pass/fail
- Example: If expected sequence is `[a, b, c, d, e]` and agent completed `[a, b, c]`, progress_score = 0.6
- Contributes 60% of the sequence weight to overall score instead of 0%
- Console output shows progress percentage for incomplete sequences

### Fixed
- **`--runs` CLI flag**: Now properly implemented (was documented but missing in v0.1.5)

## [0.2.0] - 2026-01-10

### Added

#### Flexible Sequence Evaluation (Breaking Change)
- **Three sequence matching modes**: `subsequence` (new default), `exact`, and `unordered`
- `subsequence`: Expected tools must appear in order, but extra tools are allowed between them
- `exact`: Legacy strict matching - tools must match exactly in count and order
- `unordered`: Expected tools must be called, order doesn't matter
- Mode can be set via `SequenceEvaluator(default_mode=...)` or per-test in `adapter_config.sequence_mode`

#### Industry-Standard Reliability Metrics
- **pass@k**: Probability of at least one success in k trials ("will it work eventually?")
- **pass^k**: Probability of all k trials succeeding ("will it work reliably every time?")
- Both metrics now displayed in statistical evaluation summaries
- Color-coded interpretations: green/yellow/red based on reliability thresholds

#### Suite Type Classification
- **New `suite_type` field** on test cases: `capability` or `regression`
- `capability`: Tests measuring what the agent CAN do (expect lower pass rates, hill-climbing)
- `regression`: Tests verifying the agent STILL works (expect ~100% pass rate, safety net)
- Different status indicators in console output: `🚨 REGRESSION` vs `⚡ CLIMBING`
- Suite breakdown in summary panel with regression failure alerts

### Changed
- **Default sequence mode changed from `exact` to `subsequence`** - This prevents penalizing agents for finding valid alternative paths (per Anthropic's agent evaluation best practices)
- Console reporter now shows suite type column when tests have suite types defined
- Statistical comparison table includes pass@k and pass^k columns

### Fixed
- Sequence evaluator no longer fails tests when agents use additional intermediate tools

## [0.1.5] - 2025-12-19

### Added
- **Statistical Pass/Fail System**: Variance-aware testing with configurable confidence levels for more reliable evaluations
- **Statistical Mode in CLI**: New `--runs` flag to run tests multiple times and get statistical results
- **Templates**: Added test case templates for common scenarios

### Fixed
- **LangGraph Adapter**: Fixed adapter compatibility issues
- **Config-free runs**: Allow `evalview run` without requiring a config file
- **Node SDK License**: Fixed license mismatch - now correctly uses Apache 2.0

### Documentation
- Added FAQ section and comparison table to README
- Added "Run examples directly" section
- Added design partners section
- Improved README structure for better clarity

## [0.1.4] - 2025-12-15

### Added
- **Ollama Support**: Use Ollama as LLM-as-judge provider for free local evaluation
- **Ollama Adapter**: New adapter for testing LangGraph+Ollama agents
- Auto-detect Ollama when running locally

### Documentation
- Added Ollama example project with setup guide

## [0.1.3] - 2025-12-08

### Added
- **CLI guide for creating test cases**: After each run, shows inline YAML example with instructions
- **GPT-5 and Gemini 3.0 support**: Updated model aliases for latest models

### Fixed
- `Evaluator()` constructor in quickstart command (removed deprecated `openai_api_key` parameter)

### Documentation
- Updated TROUBLESHOOTING.md with Common Pitfalls section
- Added CLI flags documentation to README, GETTING_STARTED, and QUICKSTART_HUGGINGFACE
- Improved guidance on LLM-as-judge model selection

## [0.1.1] - 2025-12-05

### Added

#### HuggingFace Integration
- **HuggingFace as LLM-as-Judge**: Use open-source models (Llama, Mixtral) for evaluation instead of OpenAI—zero cost, full privacy
- **HuggingFace Spaces Adapter**: Test Gradio-based agents hosted on HuggingFace Spaces
- New environment variables: `EVAL_PROVIDER=huggingface`, `HF_TOKEN`, `EVAL_MODEL`
- Quick start guide for HuggingFace users (`docs/QUICKSTART_HUGGINGFACE.md`)

#### Developer Experience Improvements
- **CLI flags for LLM-as-Judge**: `--judge-model` and `--judge-provider` flags for easy model switching
- **Model shortcuts**: Use simple names like `gpt-5`, `sonnet`, `llama-70b` that auto-resolve to full model names
- **OpenAI Assistant Auto-Creation**: Automatically create an assistant with user confirmation when `OPENAI_ASSISTANT_ID` is not set
- Adapter aliases for convenience: `hf` and `gradio` map to HuggingFace adapter
- Example configurations for Anthropic and HuggingFace adapters

### Changed
- **Improved Hallucination Detector**: Reduced false positives by distinguishing between actual hallucinations (false facts, invented data) and helpful general advice (recommendations, best practices)
- Updated LLM provider to use HuggingFace's unified router endpoint (`router.huggingface.co`)

### Fixed
- OpenAI Assistants adapter no longer tracks `message_creation` as a tool step (was causing unexpected tool failures)
- Assistant ID persistence to `.env.local` for session continuity

### Documentation
- Added comprehensive HuggingFace quick start guide explaining Agent vs Judge concept
- Updated `ADAPTERS.md` with HuggingFace adapter documentation
- New example projects under `examples/huggingface/` and `examples/anthropic/`

## [0.1.0] - 2025-12-03

### Added

#### Core Framework
- CLI commands: `init`, `run`, and `report`
- Interactive project initialization with `evalview init --interactive`
- YAML-based test case format with comprehensive validation
- Execution trace capture for debugging and analysis
- JSON and rich console reporting

#### Adapters
- `HTTPAdapter` - Generic REST API adapter for any agent backend
- `LangGraphAdapter` - Native integration with LangGraph agents
- `CrewAIAdapter` - Support for CrewAI agents
- `OpenAIAssistantsAdapter` - OpenAI Assistants API integration
- `TapeScopeAdapter` - TapeScope framework support
- Custom adapter extensibility through base `AgentAdapter` class

#### Evaluators
- `ToolCallEvaluator` - Validates tool/function calls (30% weight)
- `SequenceEvaluator` - Checks tool call ordering (20% weight)
- `OutputEvaluator` - LLM-as-judge output quality assessment (50% weight)
- `CostEvaluator` - Cost threshold validation
- `LatencyEvaluator` - Latency threshold validation
- Per-test adapter configuration support
- Configurable evaluator weights

#### Testing Infrastructure
- Comprehensive test suite with 154+ tests across 22 test classes
- Test coverage for all core components
- Async testing support with pytest-asyncio
- Mock fixtures for OpenAI and HTTP adapters
- Test markers: `unit`, `integration`, `evaluator`, `adapter`

#### Development Tools
- Makefile with common development commands
- Black code formatting (100 char line length)
- Ruff linting configuration
- Mypy strict type checking
- Development mode installation support

#### Documentation
- Comprehensive README with quick start guide
- CONTRIBUTING.md with development workflow
- Architecture documentation
- Adapter development guide (ADAPTERS.md)
- Framework integration guide (FRAMEWORK_SUPPORT.md)
- Cost tracking documentation (COST_TRACKING.md)
- Debugging guide (DEBUGGING.md)
- Database setup guide (DATABASE_SETUP.md)

#### SDKs and Integrations
- Node.js SDK with Express/Next.js middleware
- Backend integration examples
- Stock analysis example test case

#### Features
- Case-insensitive test filtering with smart substring matching
- Detailed per-test reports with query and response
- Cost and latency tracking in execution traces
- Rich terminal output with color-coded results
- Verbose debug mode for troubleshooting
- Environment variable support for API keys

### Fixed
- Test case loader validation edge cases
- Async handling in HTTP adapters
- Type hints compatibility with Python 3.9+

### Security
- API key management via environment variables
- .gitignore configuration for sensitive files
- Input validation using Pydantic models

## [0.0.1] - Initial Development

### Added
- Initial project structure
- Basic CLI framework
- Core type definitions

---

## Release Types

- **Major version** (X.0.0): Breaking changes
- **Minor version** (0.X.0): New features, backward compatible
- **Patch version** (0.0.X): Bug fixes, backward compatible

## Categories

- **Added**: New features
- **Changed**: Changes in existing functionality
- **Deprecated**: Soon-to-be removed features
- **Removed**: Removed features
- **Fixed**: Bug fixes
- **Security**: Security fixes and improvements

[Unreleased]: https://github.com/hidai25/eval-view/compare/v0.2.3...HEAD
[0.2.3]: https://github.com/hidai25/eval-view/compare/v0.2.0...v0.2.3
[0.2.0]: https://github.com/hidai25/eval-view/compare/v0.1.5...v0.2.0
[0.1.5]: https://github.com/hidai25/eval-view/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/hidai25/eval-view/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/hidai25/eval-view/compare/v0.1.1...v0.1.3
[0.1.1]: https://github.com/hidai25/eval-view/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/hidai25/eval-view/releases/tag/v0.1.0
