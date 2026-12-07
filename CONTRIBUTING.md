# Contributing

Thanks for your interest in Keyscribe! Bug reports, transcription problems and pull requests are all welcome.

## Reporting a problem

Open an [issue](https://github.com/jasonpantoronto/Keyscribe/issues/new/choose) and include:

- the Keyscribe version (**Settings → About**) and the accuracy setting you used;
- your GPU, or "none", as shown under **Settings → Processor**;
- what happened and what you expected; for a wrong sheet, the bar numbers help;
- the log file, `%LOCALAPPDATA%\Keyscribe\logs\keyscribe.log`.

Please don't attach copyrighted recordings. A description of the song, or a short excerpt you have the rights to, is enough.

## Making changes

- **Running from source.** See [docs/BUILDING.md](docs/BUILDING.md#running-from-source-windows). The UI is plain HTML, CSS and JavaScript in `app/web`, so no build step is needed.
- **Tests.** Run the tests that cover your change ([docs/TESTING.md](docs/TESTING.md)). If your change affects the sheet music, also run `tests/test_engrave_fuzz.py`.
- **Code style.**
  - Keep the code style of the file you are editing: Python 3.12 with type hints where they help, and 120-character lines.
  - Keep the app self-contained. Add no network access besides the engine and model downloads, and no telemetry.
- **New models.** A new model needs:
  - a published checkpoint with a licence that allows redistribution or download;
  - its SHA-256 hash in `engine.py`;
  - an entry in `THIRD_PARTY_NOTICES.txt` and `docs/MODELS.md`;
  - a benchmark showing it helps ([docs/ACCURACY.md](docs/ACCURACY.md)).
- **Pull requests.** Describe what changed and how you tested it. UI changes need before and after screenshots.

By contributing you agree that your contributions are licensed under the project's [MIT License](LICENSE).
