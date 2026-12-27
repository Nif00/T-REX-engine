# t-rex-engine

Run big mixture-of-experts models on an ordinary NVIDIA gaming card.

t-rex-engine is a C++/CUDA engine and server for `.trex` models. It keeps the busiest experts in VRAM and the rest in
system RAM or on your SSD, so the model can be several times bigger than the card.

Point it at a `.trex` file and you get a chat page, OpenAI, Anthropic and Responses APIs, tool calling, JSON output,
image input (Windows, for models with vision) and optional speculative decoding.

## What it needs

- An NVIDIA GeForce RTX 30, 40 or 50 series card with a current driver.
- A CPU with AVX2 (AVX-512 is used when present).
- A `.trex` model file, preferably on an SSD.
- Enough system RAM for the model, or an SSD to make up for it: see below.

## What has been tested

Everything was run on one PC: Windows 11, RTX 3060 Ti (8 GB), Ryzen 7 5700X3D, 64 GB RAM. The sizes and speeds on this
page were measured there with a 34 GB model, so expect yours to differ.

- **Other cards.** The kernels are compiled for RTX 40 and 50 as well, but no one has run them on those cards. Small
  cards were simulated with `--vram-limit`.
- **Several GPUs.** Only tried as two engines on the same card.
- **Linux.** The C++ passes a g++ syntax check. The CUDA code has not been compiled and nothing has been run.

`--doctor` checks the GPU, driver, CPU, RAM and model file, and is the first thing to run on a new PC:

```powershell
.\build\t-rex-engine.exe -m C:\models\model.trex --doctor
```

## Video memory

The engine plans around the free VRAM it finds at start; there is nothing to configure. With the test
model it works out like this:

| Free VRAM | What happens |
|---|---|
| under about 3.3 GB (4 GB cards) | Part of the model core stays in system RAM. Works, slower. No expert cache. |
| about 3.3 to 5 GB (6 GB cards) | The core is on the card, with a small expert cache. |
| about 6 GB and up (8 GB cards and larger) | The rest of the card caches experts. More VRAM means fewer copies per token. |

## System memory

The experts live outside the card, in one of two places.

- **Enough free RAM:** the experts are copied into locked RAM. Fastest. The test model needs about 33 GB free for this,
  so normally a 64 GB PC.
- **Less than that**: they are read straight from the model file through a memory mapping, and the system keeps what
  fits in RAM. Tokens that need an expert not in RAM wait for the drive, so keep the model on an SSD.
  Even with everything cached this is slower than locked RAM. On the test PC, at the same VRAM, it read prompts at
  24 against 105 tokens/s and generated at 16 against 35.

The engine picks one and says which. `--mmap` and `--no-mmap` force it.

## Build

Needs Visual Studio 2022 (or Build Tools) with the C++ workload and CMake, Ninja, and CUDA Toolkit 12.8 or newer.

```powershell
.\build.ps1
```

The result is `build\t-rex-engine.exe`. It holds kernels for compute capability 8.0, 8.6, 8.9, 9.0 and 12.0, and does
not need the Visual C++ redistributable.

On Linux, configure `CMakeLists.txt` with CMake, Ninja, g++ and the same CUDA Toolkit. This is untested (see above), and
image input is not available there.

## Run

One prompt:

```powershell
.\build\t-rex-engine.exe -m C:\models\model.trex -p "Explain a hash table." -n 128
```

With an image (PNG, JPEG, BMP or GIF; `--image` can be repeated):

```powershell
.\build\t-rex-engine.exe -m C:\models\model.trex -p "What is in this picture?" --image photo.jpg -n 200
```

The server, with a chat page on `http://127.0.0.1:8080`:

```powershell
.\build\t-rex-engine.exe -m C:\models\model.trex --serve
```

## Server

| API | Path |
|---|---|
| OpenAI chat and completions | `/v1/chat/completions`, `/v1/completions` |
| OpenAI Responses | `/v1/responses` |
| Anthropic Messages | `/v1/messages`, `/v1/messages/count_tokens` |
| Model list and engine state | `/v1/models`, `/v1/engine/status` |

- **Tools and JSON.** Tool definitions, `tool_choice` and `response_format` (`json_object` or a JSON schema) are
  supported. Forced calls and schemas restrict which tokens can be sampled.
- **Model name.** The server reports the model under its file name, without `.trex`.
- **Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `repetition_penalty`, `frequency_penalty`,
  `presence_penalty`, `logit_bias` and `stop`. The same prompt, settings and seed repeated the same reply on the test PC.
- **Reasoning effort.** `low`, `high` or `max`. `minimal` counts as low, `medium` as high, `xhigh` as max, and `none`
  turns thinking off.
- **Not supported.** `logprobs`, and `n` above 1.
- **Access.** The server listens on this PC only. To open it to the network, use `--host 0.0.0.0` together with
  `--api-key <key>` (or the `TREX_API_KEY` variable). Web pages can only call it if they are served from this PC;
  `--cors-origin <url>` allows another one.

### Several requests at once

By default one reply is generated at a time and the others wait. `--slots <N>` (up to 8) keeps N conversations on the
GPU and takes turns between them. This shortens the wait for a second user; it does not add speed. Each slot takes VRAM
from the expert cache.

### Several GPUs

`--device 0,1` loads one engine per card and spreads requests over them. It does not split a single reply across cards,
and it needs `--serve`.

## Speculative decoding

For models with an MTP drafter, the drafter can guess a few tokens ahead and the model checks them in one pass. It needs
a drafter file, which is made once from an EXL3 quant of the model that includes the MTP weights, using the ExLlamaV3
fork and its Python:

```powershell
python tools\pack_mtp.py C:\exllamav3-trex C:\models\exl3-with-mtp C:\models\model.trexmtp
```

```powershell
.\build\t-rex-engine.exe -m C:\models\model.trex --serve --draft C:\models\model.trexmtp
```

**It is off by default, and on an 8 GB card it makes generation slower.** The drafter takes about 0.7 GB of VRAM away
from the expert cache, and checking several tokens costs much more than one. On the 3060 Ti a prose reply went from
37 to 23 tokens/s, although 66 of 116 guesses were right. It may help on a card with room for many more experts; that has
not been measured.

`--draft-p` sets how sure the drafter must be to keep guessing (default 0.5), and `--draft-cache` how much VRAM its
experts get.

## Options

| Option | Meaning |
|---|---|
| `--ctx <N>` | Context length (default 16384). Each token takes about 10 KB of VRAM on the test model. |
| `--slots <N>` | Conversations kept on the GPU side by side. |
| `--vram-reserve <MiB>` | VRAM to leave free for other programs (default 256 up to 6 GB cards, else 384). |
| `--vram-limit <MiB>` | Plan as if only this much VRAM were free. |
| `--mmap`, `--no-mmap` | Force where the experts are read from. |
| `--device <N[,M...]>` | Which GPU or GPUs. |
| `--cpu-moe`, `--hybrid-moe` | Run experts on the CPU, all of them or only cache misses. |
| `--self-test` | Check output parity and measure speed. |

`--help` lists the rest.

## Known limits

- With `--draft` the numbers are rounded slightly differently from plain decoding, because several tokens are checked
  in one pass. Long replies can differ even at temperature 0. Another GPU, or experts on the CPU, may also round
  differently.
- Prompts have been tried up to about 19,000 tokens, far below the model's limit.
- The engine needs an x86-64 CPU with AVX2; there is no Arm build.
- Speed has not been tuned for any card but the 3060 Ti.

## Troubleshooting

- **`VirtualAlloc` or "Could not lock" errors, or a very slow load:** another program is using RAM. Close it, or pass `--mmap`.
- **"Not enough VRAM for the working buffers":** close other GPU programs or lower `--ctx`.
- **Slow tokens in low-memory mode:** move the model to an SSD.
