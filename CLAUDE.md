# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A research experiment comparing memory-management strategies for LLM multi-agent
systems, using a synthetic customer-support ticket pipeline as the testbed. There is
no application code to build/serve — the repo is a dataset generator plus a single
Colab notebook that runs the experiment and produces evaluation plots.

## Commands

Regenerate the dataset (deterministic given `--seed`; outputs go to `data/` by default):

```bash
python data/generate_dataset.py [--n-customers 15] [--n-tickets 150] [--seed 42] [--out-dir .]
```

There is no build, lint, or test suite in this repo. The experiment itself is run by
executing `notebooks/memory_experiment.ipynb` top-to-bottom (in Google Colab — it uses
`google.colab` APIs for Drive mounting and secrets).

## Architecture

### Data generation (`data/generate_dataset.py`)

Produces three JSON files consumed by the notebook: `customers.json`, `kb_docs.json`,
`tickets.json`. The key design idea: tickets are generated as a single **global stream**
that interleaves multiple customers' tickets, and some tickets are **follow-ups** that
refer back to an earlier "opening" ticket from the *same* customer at a deliberately
varied distance (`reference_gap`, measured in tickets-back in the global stream, drawn
toward `gap_targets=(2, 5, 15, 30, 50)`). `reference_gap` is the independent variable the
whole experiment is testing: it's what determines whether a memory strategy still has
the needed context by the time the follow-up arrives.

Each ticket also carries `ground_truth_resolution` and `required_context` (the minimal
ticket_ids/kb doc_ids/profile facts needed to resolve it correctly), so scoring can check
not just surface correctness but whether the right context was actually available.
~12% of tickets are filler/noise with no required prior context, used to dilute the
stream.

### Experiment notebook (`notebooks/memory_experiment.ipynb`)

Runs a 3-agent pipeline — **Intake → Specialist → Escalation** — over the ticket stream,
once per memory strategy, and compares strategies on accuracy, context efficiency,
recall under stress (accuracy vs. `reference_gap`), and resource utilization (tokens/
latency from real Anthropic API usage, not estimates).

Structure, in execution order:

1. **Data loading** — mounts Google Drive (`/content/drive/MyDrive/Colab Uploads`) and
   loads the three JSON files from there; falls back to the local working directory,
   then to an interactive `files.upload()` prompt if neither has them. If you're
   debugging "files not uploading," check this Drive path first — it's the most likely
   point of failure (folder name/location must match exactly).
2. **LLM client (`call_claude`)** — wraps `anthropic.Anthropic`, returns `(text, usage)`
   where `usage` has real `input_tokens`/`output_tokens`/`latency_sec` from the API
   response. This is the only provider-specific code; swapping providers means writing
   a parallel `call_openai` with the same `(text, usage)` shape and pointing the agent
   functions at it.
3. **Grading (`score_resolution`)** — fully deterministic, no LLM judge. Extracts key
   identifying facts (invoice/order/bug IDs, dollar amounts, specific account fields) via
   regex from the *original* ticket (or the ticket being followed up on) and checks
   whether they appear in the agent's final resolution text.
4. **Memory strategies** — the variable under test, both implementing `get_context(ticket)`
   / `add(ticket, resolution)`:
   - `SharedMemory`: one bounded FIFO buffer (`max_entries=15`) shared across *all*
     customers and agents. Expected to fail once `reference_gap` exceeds the buffer size.
   - `CuratedMemory`: an unbounded per-`ticket_id` index plus category-matched KB lookup.
     Does an oracle-style direct lookup (`refers_to_ticket_id` → stored record) rather than
     embedding/similarity search — intentionally an idealized upper bound, not a realistic
     retrieval system.
5. **Agents** — `intake_agent` never sees memory/history, only the ticket + customer
   tier. `specialist_agent` and `escalation_agent` only see whatever the active memory
   strategy's `get_context()` returns; this is the only thing that varies between the two
   experiment runs. Escalation triggers automatically when the Specialist self-reports
   `confidence: low`.
6. **Pipeline (`run_pipeline`)** runs the three agents per ticket in stream order, scores
   the result, and records token/latency/escalation metrics into a DataFrame.
7. **Evaluation cells** compute accuracy, context efficiency (chars/tokens of context
   passed to Specialist), recall-under-stress (accuracy binned by `reference_gap`), and
   resource utilization (total tokens, avg latency, escalation rate) for `shared` vs.
   `curated`.

### Known next steps noted in the notebook

- Add `call_openai` (same `(text, usage)` shape) to compare providers.
- Replace `CuratedMemory`'s oracle direct lookup with real embedding similarity search
  to make it a less idealized baseline, then re-run the recall-under-stress comparison.
