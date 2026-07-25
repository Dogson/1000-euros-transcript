# Mille Euros Transcript

Python automation for "Le Jeu des 1000 euros".

The project fetches the latest RSS episode, downloads the audio, transcribes it with
local Whisper or the OpenAI API, extracts questions and answers with OpenAI, then
syncs the structured data to a Notion database.

## Requirements

- Python 3.10 or newer
- The optional `local` dependency and `ffmpeg` available in your `PATH` when using local Whisper
- A Notion integration token and database
- An OpenAI API key

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The base installation uses transcription with the OpenAI API by default, without
installing Whisper or PyTorch. To enable local Whisper transcription, install the
`local` extra:

```powershell
python -m pip install -e ".[local]"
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

For local Whisper transcription on macOS or Linux, also run:

```bash
python -m pip install -e ".[local]"
```

## Secrets

Secrets must be provided through environment variables and must not be added to
`config/config.json`:

- `NOTION_TOKEN`: Notion integration token
- `OPENAI_API_KEY`: OpenAI API key used for extraction and, when selected, transcription

For local development, copy `.env.example` to `.env`, then replace both placeholders.
The application automatically reads `.env` from the current working directory.

Values already defined in the process environment take priority over `.env`. For
example, they can be set for the current PowerShell session:

```powershell
$env:NOTION_TOKEN = "your-notion-token"
$env:OPENAI_API_KEY = "your-openai-api-key"
```

On macOS or Linux:

```bash
export NOTION_TOKEN="your-notion-token"
export OPENAI_API_KEY="your-openai-api-key"
```

In production, inject these variables through the platform's secret manager or
service configuration instead of deploying a `.env` file. Local `.env` files are
ignored by Git.

## Configuration

Runtime settings live in `config/config.json`. The code should not be changed to point to another Notion schema, output directory, model, or RSS feed.

Important keys:

- `rss_url`: show RSS feed URL
- `notion_data_source_id`: target Notion data source ID
- `transcription_provider`: `openai` by default, or `local` for local Whisper
- `whisper_model`: local Whisper model name, such as `base`, `small`, or `medium`
- `openai_transcription_model`: OpenAI speech-to-text model (default: `gpt-4o-transcribe`)
- `openai_model`: OpenAI model used for structured extraction
- `question_types`: allowed question type labels
- `paths`: log and temporary output directories
- `notion_properties`: target Notion property names

To transcribe directly with the OpenAI API, set:

```json
{
  "transcription_provider": "openai",
  "openai_transcription_model": "gpt-4o-transcribe"
}
```

## Run

With the installed console script:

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

## Docker

The container is designed as a one-shot task: it starts the workflow, returns the
application exit code, and stops. Logs, temporary output, configuration, secrets,
and the optional Whisper model cache stay on the host through bind mounts.

Prepare the host files and directories:

```bash
cp config/config.sample.json config/config.json
cp .env.example .env
mkdir -p logs out .docker-cache
```

Fill `config/config.json` and `.env`, then set `DOCKER_UID` and `DOCKER_GID` in
`.env` to the result of `id -u` and `id -g`. This lets the container write files
as the host account instead of creating root-owned files.

The default `runtime-api` image is optimized for
`"transcription_provider": "openai"`:

```bash
docker compose build task
docker compose run --rm task
```

For `"transcription_provider": "local"`, set
`DOCKER_TARGET=runtime-local` in `.env` before building. That target also installs
OpenAI Whisper, a CPU-only PyTorch runtime, and `ffmpeg`. Downloaded Whisper
models are retained in `.docker-cache` between runs.

Rebuild the image whenever dependencies or application source files change:

```bash
docker compose build --pull task
```

### Host cron

Build the image once before enabling cron. The following crontab entry runs at
07:00 from Monday through Friday. It uses only absolute executable and project
paths, disables TTY allocation, removes the stopped container, and prevents
overlapping runs with a non-blocking `flock` lock:

```cron
0 7 * * 1-5 /usr/bin/flock -n /opt/mille-euros-transcript/.cron.lock /usr/bin/docker compose --project-directory /opt/mille-euros-transcript --file /opt/mille-euros-transcript/compose.yaml run --rm -T task >> /opt/mille-euros-transcript/logs/cron.log 2>&1
```

Replace `/opt/mille-euros-transcript` with the absolute path to the checkout and
confirm the executable locations with `command -v docker` and
`command -v flock`. The cron account must be allowed to use Docker and must own
the mounted directories and lock file location.

## Project Structure

```text
config/                         Sample runtime configuration
scripts/                        Launch scripts
src/mille_euros_transcript/     Application package
  audio.py                      Audio download and transcription
  config.py                     Configuration loading and validation
  extraction.py                 OpenAI structured extraction
  logging_config.py             Logging setup
  main.py                       CLI entry point
  notion.py                     Notion read/write operations
  rss.py                        RSS parsing helpers
  workflow.py                   Application orchestration
```

## Development Rules

- Code, identifiers, comments, and logs are written in English.
- Non-secret configuration changes belong in `config/config.json`, not in source code.
- Secrets belong in environment variables and must never be committed.
- Commits follow Conventional Commits.
- The virtual environment, logs, temporary audio, and local config are not committed.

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
