# Mille Euros Transcript

Python automation for "Le Jeu des 1000 euros".

The project fetches the latest RSS episode, downloads the audio, transcribes it with Whisper, extracts questions and answers with OpenAI, then syncs the structured data to a Notion database.

## Requirements

- Python 3.10 or newer
- `ffmpeg` available in your `PATH` for Whisper
- A Notion integration token and database
- An OpenAI API key available to the OpenAI SDK, usually through `OPENAI_API_KEY`

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Copy the sample configuration and fill the required values:

```powershell
Copy-Item config\config.sample.json config\config.json
```

On macOS or Linux:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp config/config.sample.json config/config.json
```

## Configuration

Runtime settings live in `config/config.json`. The code should not be changed to point to another Notion schema, output directory, model, or RSS feed.

Important keys:

- `rss_url`: show RSS feed URL
- `notion_key`: Notion integration secret
- `database_id`: target Notion database ID
- `whisper_model`: local Whisper model name, such as `base`, `small`, or `medium`
- `openai_model`: OpenAI model used for structured extraction
- `question_types`: allowed question type labels
- `paths`: log and temporary output directories
- `notion_properties`: target Notion property names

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
- Configuration changes belong in `config/config.json`, not in source code.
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
