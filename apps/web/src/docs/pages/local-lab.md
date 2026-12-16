# Local model lab

The local lab will let you run a small open model on your own computer and open the result straight in the atlas. **That is coming in the next release.** For now the viewer only opens recordings, and the lab's capture step runs from the command line.

## Capture from the command line today

You need Python and PyTorch, and a model on your machine (or one you allow to be downloaded). Inference runs locally. Nothing is sent anywhere.

Capture one prompt:

```
neural-atlas capture --model <folder-or-hf-id> --prompt "Your prompt" --out answer.natlas
```

Options for `capture`:

| Flag | Meaning |
| --- | --- |
| `--model` | local model folder or Hugging Face id (required) |
| `--revision` | model revision to use |
| `--prompt` | the prompt text (required) |
| `--raw` | skip the chat template |
| `--max-new-tokens` | 1 to 128, default 64 |
| `--max-prompt-tokens` | 1 to 256, default 256 |
| `--dtype` | `bfloat16` or `float32` (default `float32`), the compute precision |
| `--storage` | `float16` (default) or `float32`, how values are stored |
| `--out` | output path ending in `.natlas`, which must not exist yet (required) |

Capture many prompts with one model load:

```
neural-atlas capture-suite --model <folder-or-hf-id> --suite prompts.json --out-dir recordings/
```

The suite file is a JSON list of objects with `id` (lowercase letters, digits and `-`), `category` and `prompt`. `capture-suite` accepts `--revision`, `--max-new-tokens`, `--max-prompt-tokens`, `--dtype` and `--storage` too.

Check and summarise a recording:

```
neural-atlas validate answer.natlas
neural-atlas inspect answer.natlas
```

`validate` prints any problems and exits with status 1 if there are any. `inspect` prints the model, token counts, layers, size and sample statistics.

Then open the file in the viewer with **Open**, or drop it onto the page.

## Technical detail

- The captured tensor is the MLP input to `down_proj` (`mlp.intermediate`), recorded at the hook location named in `model.json`.
- Prompts are limited to 256 tokens and answers to 128 tokens so recordings stay small.
- A partial or cancelled capture carries an explicit status and coverage. Missing values are never guessed.
