# Mille Euros Transcript

Python automation for "Le Jeu des 1000 euros".

The project reads the show catalog from the Radio France Open API (GraphQL),
prefers the transcript published by Radio France for each episode, and falls back
to downloading the audio and transcribing it with the OpenAI API, local Whisper,
or local transcribe.cpp. Questions and answers are extracted with the OpenCode Go
API and appended to `output/questions-reponses.json`; episodes whose title matches
the configured special-episode keyword are written to a dedicated file instead
(`output/questions-reponses-special-jeunes.json` by default).

It supports:

- a daily run that processes the latest unprocessed episode;
- a quota-aware backfill of older episodes, newest first;
- a resumable `batch` command for manifest-based local transcription and extraction
  with SQLite state.

## Requirements

- Python 3.10 or newer
- A Radio France Open API key for episode catalog access
- An OpenCode Go subscription and API key for question extraction
- An OpenAI API key when transcribing with the OpenAI API
- `ffmpeg` in `PATH` when using local transcription (Whisper or transcribe.cpp)

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The base installation uses OpenAI transcription when configured with
`"transcription_provider": "openai"`. For local Whisper transcription, install the
`local` extra:

```powershell
python -m pip install -e ".[local]"
```

For local transcribe.cpp transcription (used by the sample configuration and the
`batch` command), install the `transcribe` extra and download the models:

```powershell
python -m pip install -e ".[transcribe]"
mille-euros-transcript download-models
```

Copy the sample configuration and fill the required values:

```powershell
Copy-Item config\config.sample.json config\config.json
Copy-Item .env.example .env
```

On macOS or Linux:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp config/config.sample.json config/config.json
cp .env.example .env
```

## API Keys and Secrets

Secrets must be provided through environment variables and must not be added to
`config/config.json`:

- `RADIOFRANCE_API_KEY`: Radio France Open API key, sent in the `x-token` header
  (request one on <https://developers.radiofrance.fr>)
- `OPENCODE_API_KEY`: OpenCode Go API key used for question extraction
- `OPENAI_API_KEY`: OpenAI API key used for transcription when
  `transcription_provider` is `openai`

For local development, copy `.env.example` to `.env`, then replace the placeholders.
The application automatically reads `.env` from the current working directory.

Values already defined in the process environment take priority over `.env`. For
example, they can be set for the current PowerShell session:

```powershell
$env:RADIOFRANCE_API_KEY = "your-radio-france-api-key"
$env:OPENCODE_API_KEY = "your-opencode-api-key"
$env:OPENAI_API_KEY = "your-openai-api-key"
```

On macOS or Linux:

```bash
export RADIOFRANCE_API_KEY="your-radio-france-api-key"
export OPENCODE_API_KEY="your-opencode-api-key"
export OPENAI_API_KEY="your-openai-api-key"
```

In production, inject these variables through the platform's secret manager or
service configuration instead of deploying a `.env` file. Local `.env` files are
ignored by Git.

## Configuration

Runtime settings live in `config/config.json`. The code should not be changed to
point to another output directory, model, or show URL.

Important keys:

- `radiofrance_show_url`: show URL used with the Radio France Open API
  (sample: `https://www.radiofrance.fr/franceinter/podcasts/le-jeu-des-1000`)
- `openapi_page_size`: number of episodes requested per Open API page for backfill
  (default and sample: `25`; larger pages such as `100` work but are much slower
  and more likely to hit upstream `502` timeouts)
- `openapi_call_budget`: maximum Radio France Open API calls in a rolling 24-hour
  window (default: `900`, must be between `1` and `1000`)
- `transcription_provider`: `openai` or `local`
- `whisper_model`: local Whisper model name, such as `base`, `small`, or `medium`
- `local_transcription`: local transcription settings:
  - `engine`: `whisper` or `transcribe_cpp`
  - `primary_model`, `fallback_model`: model paths, or `null` to disable fallback
  - `language`: language code (default: `fr`, `null` for auto)
  - `backend`: `auto`, `vulkan`, or `cpu` (transcribe.cpp)
  - `primary_transcript_style`, `fallback_transcript_style`: `clean`, `verbatim`, or `null`
- `openai_transcription_model`: OpenAI speech-to-text model (default: `gpt-4o-transcribe`)
- `opencode_model`: OpenCode Go model used for structured extraction (sample:
  `deepseek-v4.1-flash`)
- `request_timeout_seconds`: timeout for Open API and audio download requests
- `extraction_timeout_seconds`: timeout for the extraction request (default: `300`)
- `question_types`: allowed question type labels
- `special_episodes`: routing of special episodes to a separate output file:
  - `title_keywords`: list of keywords searched in episode titles (default and
    sample: `jeunes`, `enfants`); matching ignores case and accents, treats quotes
    and punctuation as separators, and requires the plural form (for example
    `jeunes` and `enfants`, not `jeune` or `enfant`)
  - `output_file`: dedicated output file name in the output directory (default and
    sample: `questions-reponses-special-jeunes.json`)
- `paths`: log and output directories

Question extraction calls the OpenCode Go API at
`https://opencode.ai/inference/go/openai/v1` with `OPENCODE_API_KEY`. Each request
sends an `x-opencode-session` header and a dedicated `User-Agent`.

To use the OpenAI API for transcription instead of local transcription, set:

```json
{
  "transcription_provider": "openai",
  "openai_transcription_model": "gpt-4o-transcribe"
}
```

## Radio France Open API and Quota

Episodes are listed with the `diffusionsOfShowByUrl` GraphQL query on
`https://openapi.radiofrance.fr/v1/graphql`. The API key is sent only in the
`x-token` header and is never written to logs or URLs.

The official quota is 1,000 calls per day and per API key. This project enforces a
stricter rolling 24-hour budget (`openapi_call_budget`, default 900) to keep a
safety margin. Every HTTP attempt, including retries and failed calls, reserves a
slot in `output/state/openapi-quota.json` before being sent. When the budget is
exhausted or the API returns HTTP 429, the command stops cleanly and reports when
the next call is allowed. HTTP 401/403 stops immediately; 5xx and network errors
are retried with exponential backoff, capped at 5 attempts per request.

Other quota-friendly behavior:

- The daily run requests only the latest episode (`first: 1`).
- Backfill walks pages newest first and stops as soon as `--limit` episodes have
  been processed. At the default page size of 25, a complete catalog walk costs
  roughly 140 calls, well within the 900-call rolling budget.
- No catalog snapshot or raw API payload is cached on disk, and downloaded audio is
  deleted as soon as transcription finishes. Only the quota ledger and the
  extracted output are persisted, in line with the Open API terms that forbid
  storing API data or media durably.
- `quota-status` displays the calls used in the last 24 hours. Avoid running
  multiple commands concurrently against the same output directory, since the
  quota ledger is a local JSON file updated atomically but without locking.

Request examples:

```graphql
query GetDiffusions($url: String!, $first: Int!, $after: String) {
  diffusionsOfShowByUrl(url: $url, first: $first, after: $after) {
    edges {
      cursor
      node {
        id
        title
        url
        published_date
        podcastEpisode {
          title
          url
          playerUrl
        }
      }
    }
  }
}
```

## Transcripts and Output

For each episode, the workflow first tries the Radio France transcript endpoint:

```text
https://www.radiofrance.fr/transistor/aod/{source_id}/transcript
```

When available, its segments are joined and sent directly to question extraction.
When unavailable (HTTP 404 or error), the workflow downloads the audio from
`podcastEpisode.url`, transcribes it with the configured provider, and deletes the
temporary audio file. Older diffusions returned by the Open API often have no
`podcastEpisode` audio URL; they are processed from the Radio France transcript
when available and skipped with a warning otherwise.

Extracted questions are stored in `output/questions-reponses.json` (or
`output/questions-reponses-special-jeunes.json` for episodes whose title matches
`special_episodes.title_keywords`), grouped by episode:

```json
{
  "episodes": [
    {
      "date": "2026-07-25",
      "source_id": "06caef5e-f663-4def-93cf-ff9d3f949172",
      "title": "Episode title",
      "questions": [
        {
          "question": "Question?",
          "answer": "Answer.",
          "type": "Bleu"
        }
      ]
    }
  ]
}
```

`source_id` is the AOD UUID of the episode (the GraphQL `id` without its numeric
suffix). Episodes are skipped when their `source_id` is already present in either
output file. Entries written before `source_id` existed are matched by `date` as a
legacy fallback. Special episodes are written only to the dedicated file and are
not added to the generic `questions-reponses.json`. Episodes exported by the
`batch` command currently use that legacy shape without `source_id`; later Open
API runs treat them as legacy entries. The `batch` export applies the same routing
rule and places the dedicated file next to the generic export path.

## Run

With the installed console script, process the latest unprocessed episode:

```powershell
mille-euros-transcript
```

Or with the launch script:

```powershell
scripts\launch.bat
```

On macOS or Linux:

```bash
./scripts/launch.sh
```

Use a custom configuration file:

```powershell
mille-euros-transcript --config path\to\config.json
```

### Backfill older episodes

Process up to 10 older unprocessed episodes, newest first:

```powershell
mille-euros-transcript backfill --limit 10
```

Restrict to a publication date range (inclusive, using the Europe/Paris
publication date) and preview without downloading or transcribing:

```powershell
mille-euros-transcript backfill --limit 50 --from-date 2024-01-01 --to-date 2024-12-31 --dry-run
mille-euros-transcript backfill --limit 50 --from-date 2024-01-01 --to-date 2024-12-31
```

`--limit` is required. A dry run still consumes Open API calls for the pages it
reads, but makes no transcription/extraction requests and writes no output.
Completed episodes are saved immediately, so a failed or quota-limited run can be
restarted with the same command. Because the Open API only paginates from the
newest episode, each backfill run walks past already processed episodes from the
top, so daily batches get slower as the archive is consumed.

Exit codes: `0` success, `1` Open API error, `2` invalid CLI usage, `75` Open API
quota or rate limit reached (safe to retry later).

Check the remaining quota:

```powershell
mille-euros-transcript quota-status
```

### Batch command

For larger local workloads, `batch` consumes an episode manifest (JSON or JSONL),
stores progress in SQLite, retries failed stages, and uses the transcribe.cpp
engine:

```powershell
mille-euros-transcript batch manifest.json --config config\config.json --limit 20
mille-euros-transcript batch manifest.json --skip-extraction
```

Manifest entries require `audio_url`; `id` (or `guid`), `title`, and `date`
(`published_at` or `published` are also accepted) are optional. The default state
file is `output/batch-state.sqlite3`. Use `--download-workers`, `--extract-workers`,
`--max-attempts`, `--no-export`, and `--export-path` to tune the run. Batch
transcription requires `"engine": "transcribe_cpp"` in `local_transcription`.

Download local transcription models from Hugging Face:

```powershell
mille-euros-transcript download-models
mille-euros-transcript download-models cohere-transcribe-2.0-nano --dest models
```

## Docker

The container is designed as a one-shot task: it starts the command, returns the
application exit code, and stops. Logs, output, configuration, secrets, models, and
the cache stay on the host through bind mounts.

Prepare the host files and directories:

```bash
cp config/config.sample.json config/config.json
cp .env.example .env
mkdir -p logs output models .docker-cache
```

Fill `config/config.json` and `.env`, then set `DOCKER_UID` and `DOCKER_GID` in
`.env` to the result of `id -u` and `id -g`. Set `DOCKER_TARGET=runtime-local` in
`.env` when using local transcription; that target installs `ffmpeg` and the
transcribe.cpp Python dependencies. Models are mounted read-only from `./models`.

Build and run the default daily command:

```bash
docker compose build task
docker compose run --rm task
```

Run backfill or quota status inside the container (pass the config path explicitly
because it replaces the default command arguments):

```bash
docker compose run --rm task backfill --config /app/config/config.json --limit 10
docker compose run --rm task quota-status --config /app/config/config.json
```

Rebuild the image whenever dependencies or application source files change:

```bash
docker compose build --pull task
```

## Project Structure

```text
config/                         Sample runtime configuration
scripts/                        Launch scripts and transcription benchmark helper
src/mille_euros_transcript/     Application package
  audio.py                      Audio download and OpenAI/Whisper transcription
  batch.py                      Manifest-based batch processing with SQLite state
  config.py                     Configuration loading and validation
  extraction.py                 OpenCode Go structured extraction
  local_asr.py                  Local transcribe.cpp engine and quality fallback
  logging_config.py             Logging setup
  main.py                       CLI entry point (daily run, backfill, batch, quota)
  models.py                     Local model download helper
  openapi.py                    Radio France Open API GraphQL client
  output.py                     JSON output read/write operations and episode routing
  quota.py                      Rolling 24-hour Open API call budget
  transcript_quality.py         Transcript quality checks
  transcripts.py                Radio France transcript lookup
  workflow.py                   Daily run and backfill orchestration
```

## Development Rules

- Code, identifiers, comments, and logs are written in English.
- Non-secret configuration changes belong in `config/config.json`, not in source code.
- Secrets belong in environment variables and must never be committed.
- Commits follow Conventional Commits.
- The virtual environment, logs, output runtime state, temporary audio, and local
  config are not committed.

## Tests

Install development dependencies:

```powershell
python -m pip install -r requirements-dev.txt
```

Run the test suite:

```powershell
python -m pytest
```

GitHub Actions runs the same suite on Python 3.10 and 3.12 for every push and
pull request.
