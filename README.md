---
title: GAIA LangGraph Agent
emoji: 🤖
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 5.25.2
app_file: app.py
pinned: false
hf_oauth: true
hf_oauth_expiration_minutes: 480
---

# GAIA LangGraph Agent

A Python research agent built for Unit 4 of the Hugging Face Agents Course. It uses LangGraph to gather evidence, draft answers, and verify them. A PowerShell-friendly CLI supports small, resumable batches. A Gradio interface lets an authorized user review and submit saved answers.

**Course result:** 8 of 20 correct (40%) on the official Unit 4 scorer, up from 4 of 20 (20%) on an earlier submission. The 40% submission included targeted rechecks where public source URLs were supplied to the agent and the agent generated and checked the answers. The score therefore describes a run that included source guidance. [Student Leaderboard](https://huggingface.co/spaces/agents-course/Students_leaderboard) · [Official score dataset](https://huggingface.co/datasets/agents-course/unit4-students-scores)

## How the agent works

1. **Plan.** The graph decides whether a question can be solved locally, can go straight to reasoning, or needs research.
2. **Gather evidence.** The reasoning node can call tools to search, read pages, analyze supplied files, or calculate. The tool node bounds repeated requests and reuses successful results within the question.
3. **Draft and verify.** The answer node builds a draft from the evidence. A verifier checks the draft against the question and evidence. If it rejects the draft and a retry remains, the graph can plan again.
4. **Format and save.** The graph returns a short answer appropriate to the question. The evaluator tracks local verification separately from official correctness and saves progress after each question. Targeted rechecks replace saved answers only when the new answer passes verification.

Gemini and Groq can be configured as the preferred text provider and fallback. The reasoning loop retains provider-specific history while it stays on the same provider. When it switches providers, it restarts reasoning from the portable context and collected evidence. Request, token, tool-call, and time limits bound work, and shared cooldowns reduce retries against a provider that just rate-limited the agent.

| Tool area | Capabilities |
| --- | --- |
| Public research | Web and Wikipedia search, focused HTML excerpts, Wikipedia sections and revisions, and small public PDFs |
| Local reasoning | Arithmetic, restricted expression evaluation, and read-only inspection of text or Python attachments |
| Documents and data | PDF pages, CSV and Excel sheets, and local processing diagnostics |
| Media | Gemini image analysis and Groq audio transcription for supported attachments |

Questions about a clip's dialogue can use accessible transcripts. Counting objects or species on screen requires video frames, and this project has no dedicated video-frame tool. Attachment questions depend on the benchmark server returning the original files.

## Repository layout

| Path | Contents |
| --- | --- |
| `agent/` | Graph, nodes, prompts, tool policy, and provider routing |
| `tools/` | Search, public page readers, attachment tools, and calculators |
| `evaluation/` | GAIA API client, checkpoint handling, result views, and submission |
| `scripts/` | Batch CLI and attachment diagnostics |
| `utils/` | Answer formatting, budgets, diagnostics, and file and URL handling |
| `tests/` | Mocked provider, graph, retry, resume, attachment, and security tests |
| `app.py` | Gradio interface with Hugging Face sign-in |

## Install on Windows

Use Python 3.11 from the repository root. Copy `.env.example` to `.env` on first setup.

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

| Setting | What to configure |
| --- | --- |
| `GOOGLE_API_KEY`, `MODEL_NAME` | Gemini credentials and a model ID available to your project |
| `GROQ_API_KEY`, `BACKUP_MODEL_NAME` | Groq credentials and a model ID available to your account |
| `MODEL_PROVIDER` | `google` or `groq` as the preferred text provider |
| `VISION_MODEL_NAME`, `AUDIO_MODEL_NAME` | Model IDs for Gemini image analysis and Groq audio transcription |
| `MAX_AGENT_STEPS`, `MAX_RETRIES` | Per-attempt reasoning limit and verification-attempt limit |
| `GROQ_MIN_REQUEST_INTERVAL_SECONDS` | Optional delay between Groq requests |
| `QUESTION_MAX_*`, `RUN_MAX_*` | Limits across one question or a batch. See `.env.example` for defaults. |
| `SPACE_ID` | Your public Hugging Face Space in `owner/space-name` format. This determines the default permitted UI account and the code link submitted to GAIA. |
| `GAIA_EVALUATOR_USERS` | Optional comma-separated Hugging Face usernames permitted to run or submit through the UI |

Set provider keys in your local `.env` or in Hugging Face Space secrets. The example file contains empty credential fields. Configure both providers if you want fallback. Check that each chosen model supports the capability it is configured for.

## Run the offline tests

The offline suite uses mocked providers and synthetic fixtures. It covers provider switching, retry bounds, checkpoint resume, submission confirmation, attachment isolation, redirects, and output formatting.

```powershell
$env:RUN_LIVE_TESTS = '0'
& .\.venv\Scripts\python.exe -m pytest tests/ -q
& .\.venv\Scripts\python.exe -m compileall -q agent evaluation scripts tools utils app.py
```

## Evaluate and inspect results

The batch command can use provider quota. Start with a batch of one, then resume with the same username. `--show` reads the checkpoint locally. The evaluation CLI saves results without submitting them.

```powershell
$GaiaUsername = 'YOUR_HF_USERNAME'
& .\.venv\Scripts\python.exe -m scripts.run_evaluation --username $GaiaUsername --no-attachments --resume --batch-size 1 --no-submit
& .\.venv\Scripts\python.exe -m scripts.run_evaluation --username $GaiaUsername --show
```

- `--retry-failed` selects failed tasks eligible for retry. `--resume` selects pending or provider-paused tasks.
- `--no-attachments` defers tasks with a manifest file. Tasks that reference an external webpage or video can still run.
- `--manifest` accepts a local copy of the complete benchmark question manifest.
- `--recheck-task` targets one question. `--source-only` with up to three `--source-url` arguments is available for debugging retrieval and verification. Keep track of any manually supplied sources when reporting benchmark results.
- The report shows checkpoint status, provider failures, model calls, tool calls, and available token counts. A local `Verified` result records the agent's judgment. The official score comes from the GAIA scorer.

## Attachment diagnostics

The default diagnostic requests the benchmark manifest and associated files, checks downloaded files locally, and reports failures by stage. It uses no model calls and performs no submission.

```powershell
& .\.venv\Scripts\python.exe -m scripts.debug_attachments
```

Use `--task-id` for a single attachment or `--use-cache` to prefer previously validated files. The diagnostic can distinguish an endpoint error such as HTTP 404 from a file validation or reader failure. The optional `--run-spreadsheet-agent` runs live inference after a spreadsheet passes local checks.

## Launch the Gradio interface

```powershell
& .\.venv\Scripts\python.exe app.py
```

Sign in with an authorized Hugging Face account. Local Gradio OAuth may require a Hugging Face CLI login or `HF_TOKEN`. The YAML at the top of this README configures a Hugging Face Spaces deployment. [Hugging Face Spaces configuration](https://huggingface.co/docs/hub/spaces-config-reference)

- **Run / Resume Evaluation** generates answers and saves each result. Use **Retry failed questions only** to retry eligible failures. **Start fresh** replaces the previous checkpoint for that account and endpoint.
- **Submit Saved Answers** sends the existing checkpoint to the scoring service. Incomplete checkpoints require explicit confirmation. The submission journal records the payload before sending it. If a request times out and scoring is uncertain, check the leaderboard before attempting the same submission again.
- Checkpoints, downloaded attachments, and logs are local runtime data and are ignored by Git. Persist `results/` on a deployment if you need to recover after restart.

## Publish to GitHub

Create an empty GitHub repository. From this folder, run the following commands after replacing the remote URL with your own. The contents of this folder become the repository root.

```powershell
git init -b main
git add .
git status --short
git commit -m "Publish GAIA LangGraph agent"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

## Credits

Built for the Hugging Face Agents Course final assignment. The GAIA benchmark and course scoring service are maintained upstream. [Final assignment](https://huggingface.co/learn/agents-course/en/unit4/hands-on) · [Course template](https://huggingface.co/spaces/agents-course/Final_Assignment_Template) · [GAIA benchmark](https://huggingface.co/gaia-benchmark)
