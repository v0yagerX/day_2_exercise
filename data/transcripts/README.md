# Earnings call transcripts (optional)

Drop transcripts here as `data/transcripts/{TICKER}/<anything>.txt` or `.md`
(for example `data/transcripts/AMD/2026-Q3-call.md`). The newest file by
modification time is picked up automatically by `earnings-analyzer build {TICKER}`;
pass `--transcript PATH` to choose a specific file instead.

Transcript files are gitignored: they are often licensed content.
