# Local model lab

The local lab runs a small open model on your own computer, streams the answer as it is generated, and opens the finished recording straight in the atlas. It is optional: the hosted site only opens recordings and never contacts your computer.

## Set it up

You need Python 3.11 or 3.12 with [uv](https://docs.astral.sh/uv/), and Node with pnpm to build the web app once.

```
cd python && uv sync
pnpm install
pnpm --filter web build
```

## Run it

```
cd python
uv run neural-atlas serve --models-root ~/models
```

It prints the address to open, for example `Neural Atlas lab: http://127.0.0.1:8765/`, and the folder where recordings are saved. Open that address in your browser. The landing page then offers **Open the local lab**. Stop the server with Ctrl+C.

Options for `serve`:

| Flag                | Meaning                                                            |
| ------------------- | ------------------------------------------------------------------ |
| `--models-root DIR` | a folder holding model folders; repeat the flag for more folders   |
| `--port`            | port to listen on, default 8765                                    |
| `--host`            | `127.0.0.1`, `::1` or `localhost` only; anything else is refused   |
| `--out-dir DIR`     | where recordings are saved, default `neural-atlas-recordings`      |
| `--ui DIR`          | the built web app, default `apps/web/dist`                         |
| `--dtype`           | `bfloat16` or `float32` (default `float32`), the compute precision |

## Which models are listed

The lab lists model folders found in the folders you pass with `--models-root`, and models already in your Hugging Face cache. A model is usable when it is a text model of a tested architecture: `llama`, `qwen2`, `qwen3`, `gemma`, `gemma2` or `gemma3_text`. It must be stored as safetensors and must not need custom code. Anything else is shown greyed out with the reason.

## Downloading a model

Nothing is downloaded unless you ask. Use **Download a model** on the lab page, enter a repository id such as `org/model-name` and confirm. Only the configuration, tokenizer and safetensors files are fetched. Gated models, such as Gemma, need a Hugging Face login first: run `hf auth login` in a terminal, and accept the model's licence on its Hugging Face page.

## What to record

| Profile  | What it records                                                                   |
| -------- | --------------------------------------------------------------------------------- |
| Standard | all MLP neurons, every token, stored as float16, top-10 predictions. Recommended. |
| Detailed | float32 storage; the residual stream comes in a later release.                    |
| Compact  | Coming later.                                                                     |

Decoding is greedy, so the same prompt gives the same answer.

## Limits

- Up to 128 new tokens per run (the page offers 32, 64 and 128).
- Prompts up to 256 tokens, counted after the chat template is applied.
- One capture at a time. You can cancel a running capture; nothing is saved in that case.

## Where recordings are saved

In the `--out-dir` folder, named like `20261217-062735-your-prompt.natlas`. A recording appears there only after it is complete and checked. When it finishes the atlas opens it, and **Export** gives you the same file, byte for byte. Recordings contain your prompt, the answer and internal activations, so think before you share one. The hosted site opens the same file with no Python.

## How it is kept private and safe

- The server only listens on this computer. It refuses any other address.
- Each launch makes a random key, kept in memory and handed only to the page the server itself serves. It is never printed or written to disk.
- Requests from other websites are rejected, so a page you happen to visit cannot use your lab.
- It only reads model folders you named with `--models-root` and your Hugging Face cache, and files that resolve outside them are not followed.
- Models that ask to run their own code are not loaded.
- The hosted site never contacts your computer, and the lab never uploads anything.
- The lab assumes a single-user computer. Other accounts on the same machine could reach it, because the server listens on this computer for everyone signed in to it.

## Capture from the command line

The same capture is available without the browser. Inference runs locally and nothing is sent anywhere.

Capture one prompt:

```
neural-atlas capture --model <folder-or-hf-id> --prompt "Your prompt" --out answer.natlas
```

Options for `capture`:

| Flag                  | Meaning                                                              |
| --------------------- | -------------------------------------------------------------------- |
| `--model`             | local model folder or Hugging Face id (required)                     |
| `--revision`          | model revision to use                                                |
| `--prompt`            | the prompt text (required)                                           |
| `--raw`               | skip the chat template                                               |
| `--max-new-tokens`    | 1 to 128, default 64                                                 |
| `--max-prompt-tokens` | 1 to 256, default 256                                                |
| `--dtype`             | `bfloat16` or `float32` (default `float32`), the compute precision   |
| `--storage`           | `float16` (default) or `float32`, how values are stored              |
| `--out`               | output path ending in `.natlas`, which must not exist yet (required) |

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
