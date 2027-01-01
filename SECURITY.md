# Security

**Please do not open a public issue for a security problem.** Use *Security → Report a vulnerability* on the GitHub page of this repository; only
the maintainer sees it. Say what an attacker could do, and how to reproduce it. This is a one-person project: expect an answer within about a week.

Only the newest version gets fixes.

## What to know when you run Judith

- **`judith-serve`** listens on your own computer only and has no password by default. Set `JUDITH_API_KEY` before opening it to a network, and put a proxy with
  HTTPS in front: it speaks plain HTTP. It has no rate limit.
- **Model folders** are read as data (safetensors, JSON, NumPy arrays without pickle); no code from a model folder is run.
- **Recordings** are opened with libsndfile, and other formats with your `ffmpeg`. Keep both up to date if strangers can send you files. The server takes the
  recording itself, never a path, and ffmpeg may not follow playlists or open addresses.
- **Pictures** are opened with Pillow (six common formats, at most 50 million pixels). Words inside a picture or a recording reach Judith like any other text.
- **`judith-mcp`** opens no files by default. `--audio`, `--images` and `--video` let the connected assistant open such files on your computer by their path. It receives the words found in them, and passes them on if it runs in the cloud.
- **Judith can be fooled.** The `guard` questions and every other answer are guesses by a model. Do not let them be the only thing between a stranger and
  something that matters.
