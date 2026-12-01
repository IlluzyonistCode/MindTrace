# MindTrace

> *Read the pattern. Understand the person.*

![Python](https://img.shields.io/badge/Python-3776AB.svg?style=flat-square&logo=Python&logoColor=white)  ![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E.svg?style=flat-square&logo=HuggingFace&logoColor=black)  ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat-square&logo=PyTorch&logoColor=white)  ![Whisper](https://img.shields.io/badge/Whisper-412991.svg?style=flat-square&logo=OpenAI&logoColor=white)  ![Rich](https://img.shields.io/badge/Rich-000000.svg?style=flat-square&logo=Python&logoColor=white)  ![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C.svg?style=flat-square&logo=Python&logoColor=white)

## Overview

MindTrace is a mental state analysis tool for Instagram chat exports. A Turkish BERT model scores sentiment per message, a lexical fallback handles offline runs, and a time-series predictor projects mood trends across a configurable forecast window. Audio messages are optionally transcribed via Whisper before analysis. All output — current state, key events, and forecast — is rendered in a rich CLI interface with optional PNG export.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Contributing](#contributing)
- [License](#license)

---

## Features

|      | Component         | Details                                                                                                                                                                                                                                                                  |
| :--- | :---------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ⚙️  | **Architecture**  | <ul><li>Modular pipeline: `parser → analyzer → predictor → visualizer`</li><li>Instagram JSON decoded from latin-1 with full emoji and reaction support</li><li>BERT sentiment via `savasy/bert-base-turkish-sentiment-cased` with lexical fallback</li><li>Sarcasm detection via contextual pattern matching over a 5-message window</li><li>Linear trend forecasting with uncertainty bands over configurable horizon</li></ul> |
| 🔩  | **Code Quality**  | <ul><li>Pure Python — no type annotations, no trailing commas, no alignment padding</li><li>ML model loaded lazily — absent `transformers` silently falls back to lexical scoring</li><li>Session state persisted as JSON under `data/sessions/`</li><li>All scoring clamped to `[0, 10]` with explicit fallback paths</li></ul> |
| 📄  | **Documentation** | <ul><li>`README.md` documents full CLI surface and installation paths</li><li>Inline model auto-detection narrated to the user at runtime</li><li>PNG export available for all sessions via `--export`</li><li>`LICENSE` file included</li></ul> |
| 🔌  | **Integrations**  | <ul><li>`transformers` + `torch` — Turkish BERT sentiment pipeline</li><li>`openai-whisper` — local audio transcription for `.ogg` / `.mp4` voice messages</li><li>`matplotlib` — chart export to PNG with dark theme</li><li>`rich` — styled terminal output with progress bars and tables</li><li>`scikit-learn` — supporting statistical utilities</li></ul> |
| 🧩  | **Modularity**    | <ul><li>`parser.py` — Instagram JSON ingestion and manual update loading</li><li>`analyzer.py` — per-message feature extraction and score computation</li><li>`predictor.py` — daily aggregation, trend analysis, and spike risk</li><li>`visualizer.py` — terminal output and PNG rendering</li><li>`transcriber.py` — Whisper audio pipeline, isolated and optional</li><li>`state.py` — session persistence and listing</li></ul> |
| ⚡️  | **Performance**   | <ul><li>Lexical fallback runs 8 000+ messages in under a second</li><li>BERT inference batched per message — GPU accelerated when available</li><li>Whisper `base` model balances speed and Turkish accuracy</li><li>Session cache avoids re-analysis on repeated `report` calls</li></ul> |

---

## Project Structure

```
└── MindTrace/
    ├── mindtrace.py
    ├── parser.py
    ├── analyzer.py
    ├── predictor.py
    ├── visualizer.py
    ├── transcriber.py
    ├── state.py
    ├── requirements.txt
    ├── README.md
    ├── LICENSE
    └── data/
        └── sessions/
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- ffmpeg *(required for Whisper audio transcription)*

### Installation

```sh
git clone "https://github.com/IlluzyonistCode/MindTrace"
cd MindTrace
pip install -r requirements.txt
```

### Usage

```sh
# Full analysis with session save
python mindtrace.py analyze --file message_1.json --session ikra

# With audio transcription
python mindtrace.py analyze --file message_1.json --audio-dir audio/ --transcribe --session ikra

# Export chart to PNG
python mindtrace.py analyze --file message_1.json --session ikra --export chart.png

# Add new messages after the export
python mindtrace.py update --session ikra --interactive

# View saved session
python mindtrace.py report --session ikra

# List all sessions
python mindtrace.py sessions
```

---

## Contributing

- [Report Issues](https://github.com/IlluzyonistCode/MindTrace/issues)
- [Submit Pull Requests](https://github.com/IlluzyonistCode/MindTrace/pulls)
- [Discussions](https://github.com/IlluzyonistCode/MindTrace/discussions)

---

## License

Distributed under the [AGPL-3.0](LICENSE) license.
