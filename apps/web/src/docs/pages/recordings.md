# Recordings

A recording is a single `.natlas` file: the prompt, the answer, the tokens, and the numbers the model produced while writing it. You can open one from the example gallery or from your own computer. The viewer never runs a model. Everything is read from the file.

## What is inside

A `.natlas` file is a ZIP archive holding:

- the model's name, checkpoint and revision, and how the recording was made;
- the prompt and answer text and each token, with its role (special, template, content or generated);
- the recorded MLP neuron values, split into chunks;
- summary statistics the colour scales use;
- a checksum for every entry.

[File format](#/docs/format) lists the exact entries.

## Verification

Opening a file first checks its structure: ZIP safety limits, required entries, the schema of each file, the format version, and consistency between entries. Each entry's SHA-256 checksum is checked the first time it is read, before its bytes are used. A background pass then checks everything else. The status bar shows **Verifying n/N** and then **Verified**.

If a check fails, the viewer stops drawing and shows an error:

- `This file isn't a valid Neural Atlas recording.`
- `This recording was made by a newer version of Neural Atlas (format {v}). Update the viewer to open it.`
- `This recording is damaged: {entry} doesn't match its checksum.`

Checksums show a file is intact. They do not show it is trustworthy. The viewer treats everything inside as untrusted data. Recording text is shown as text and never run as code.

## Privacy

> The prompt and the model's answer are stored inside the recording, in readable form. Token IDs and the recorded numbers can also reveal information about the text. Share a recording only if you are happy to share its prompt.

Opening a recording happens entirely in your browser. A file you open from your computer is not uploaded anywhere, and the viewer sends no analytics. Export downloads the original file unchanged.

## Synthetic and real examples

Examples marked **SYNTHETIC** are small made-up recordings for testing and learning the interface. Their numbers do not come from a real model. Real example recordings are from Gemma 3 1B and carry this note: _Gemma 3 1B output, subject to the Gemma Terms of Use._

## Technical detail

- Limits match the Python validator: at most 100,000 entries, JSON entries up to 64 MiB, up to 4 GiB in total, safetensors headers up to 1 MiB, ZIP_STORED entries only, and no duplicate, absolute, `..` or backslash paths and no encrypted entries.
- Viewer limit: the viewer reads a single file inside a recording only up to 1 GiB, because the browser hashes each entry in memory. Activations are stored in chunks of about 4 MiB, so normal recordings never come near it.
- Verification happens in a background worker, not on the page's main thread.
