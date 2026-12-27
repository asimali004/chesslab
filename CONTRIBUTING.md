# Contributing to ChessLab

We welcome new chess-rule edge cases, challenge generators, stricter dataset-integrity checks, documentation and usability improvements.

1. Create an isolated environment, install the local package and run the unit tests.
2. Use deterministic, original positions with explicit provenance. Do not submit hidden competition questions, proprietary game databases, personal data, or third-party code without compatible licensing.
3. For mate cases, enumerate every legal mating answer. For state cases, report full FEN using the documented en passant convention.
4. Add a regression test. Avoid exposing an answer in a model-facing prompt.
5. Keep tool-free, tool-assisted and oracle results separate. Never label a deterministic baseline as a model run.
6. Open a focused issue or pull request with the rationale, reproducible commands and test output.

New code and original fixtures are contributed under GPL-3.0-or-later; retain third-party notices. No external API credentials or payment details should ever be committed.
