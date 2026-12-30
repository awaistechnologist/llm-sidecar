# Changelog

Notable changes per release. Dates are release dates.

This file is **served, not just published**: `whats_new(since=...)` over MCP,
`changelog://llm-sidecar`, and `GET /changelog?since=...` all read it, so a
consumer can ask what changed rather than wait to be told.

That means an **Action required** section is read by people and agents you
will never meet. Write each item as a condition they can test against their
own code — "You rename image files after generation" — not as an instruction
aimed at whoever reported it. State what changed, what now breaks, and what
to do instead. Anything that does not demand a change belongs in Added,
Fixed or Changed.

## [0.17.10] — 2026-12-30

### Added

- `code_alt_context`: the context `llm-sidecar code --alt` tells the agent, when it should be smaller than
  `code_context`.

### Fixed

- A local server that ran out of memory while reading a prompt was reported as "disconnected before the reply
  finished", because oMLX sends the reason as reply text before it sends the error. That text is no longer passed on
  as an answer. The request now moves to the other Mac or the split as any memory refusal does, and if none can take
  it the error is `no_room` and says the prompt did not fit beside the model.

## [0.17.9] — 2026-12-30

### Added

- `llm-sidecar code --alt`: a second coding model, `code_alt_model`, or else the model `local` stands for.

### Fixed

- `llm-sidecar code` went straight to the local server on this Mac, so it could not use a second Mac or a split and
  failed with a memory refusal whenever this Mac was full. With the sidecar running it now goes through it, by the
  model's full name and with `local_only`.

## [0.17.8] — 2026-12-30

### Fixed

- A split is no longer given up on because the second Mac is busy. After both Macs refuse a whole model, the
  sidecar waits up to two minutes for the second Mac to finish, then sets the split up.

## [0.17.7] — 2026-12-30

### Fixed

- A memory refusal no longer switches a model's thinking back on. A 400 from oMLX's prefill guard was taken for a
  server refusing the no-think fields: once the retry without them worked, they were left off until a restart,
  and a thinking model could spend all of `max_tokens` without answering.

## [0.17.6] — 2026-12-30

### Fixed

- A model loaded right after another one left could be refused every prompt (oMLX's prefill memory guard). It
  is now unloaded and loaded again, once, when its Mac is idle.

## [0.17.5] — 2026-12-30

### Changed
- With `mac set --local on`, `local_only` requests and the `local` names may use a model split across both Macs
  (`mac split`), over the cable only. Before, they never used a split.

### Fixed
- A split left in memory no longer blocks other models: when a Mac refuses a model for memory and the split is idle, it is stopped and the model is asked again. The next request for the split model loads it again.
- When both Macs refused a whole model for memory, a split that was set up for it was not tried: the choice was
  made from size estimates alone. It is tried now, before any `fallback`.

## [0.17.4] — 2026-12-30

### Added
- `llm-sidecar config images-yield on`: when this Mac refuses a local model for want of memory, an image model
  the sidecar is holding but not using is dropped and the call is made once more. The next picture loads it
  again. Off by default; a picture being drawn is never interrupted.

## [0.17.3] — 2026-12-26

### Action required
- **You retry when `X-Sidecar-Error` is `busy`, and a local model that does not fit used to arrive as `busy`.**
  A refusal for want of memory (oMLX's memory guard, "does not fit", HTTP 507, on either Mac) is now
  `no_room`, HTTP 507, with no `Retry-After`. Do not wait and retry. Send `"fallback": true` with
  `local`, ask for a smaller model such as `local-alt`, or close apps. `busy` remains for a full queue
  (429, 503).

### Fixed
- Error messages from a model server were cut at a fixed length, mid-word. They are cut at a word now.

## [0.17.2] — 2026-12-23

### Fixed
- With `mac set --local on`, a `local_only` request is no longer refused when oMLX on this Mac is switched off:
  it goes to the second Mac over the cable. A server that is only slow, or that may be EXO, is still refused.

## [0.17.1] — 2026-12-23

### Added
- `llm-sidecar mac set --local on`: a second Mac you own counts as part of the
  local setup. `local_only` requests and the names `local`, `local-alt` and
  `local-code` may then use it, over the cable only and never split. `local-alt`
  prefers a model there. Off by default. An app's promise then reads "stays on
  your local inference setup", not "stays on this Mac".
- Guided setup on Apple Silicon offers oMLX as well as Ollama when nothing is
  installed to run models, and warns when both are running.

## [0.17.0] — 2026-12-22

### Action required
- You send a bare name such as `text-embedding-3-small` to `/v1/embeddings` or
  `/v1/rank`: leave `model` out, or give a full id.
- You fetch `/app/images/…` with the daemon token as `?t=`: send it in the
  `Authorization` header instead.
- You read the exit status of `llm-sidecar verify --json`: it is now 1 when a
  claim is contradicted, as it is without `--json`.
- You call an MCP tool with an argument it does not have: it is now refused.
  Leave the argument out.
- You read the exit status of `llm-sidecar config clear-key`: it is now 1 when a
  running daemon refused the change and still has the key.

### Added
- **A second Mac running oMLX** (`llm-sidecar mac`). Requests go to it when this
  Mac is busy, full or not running oMLX, and each Mac covers for the other.
  A cable only (Thunderbolt or USB) unless `--wifi on`; `--use manual` or `off` to override.
  `local_only` and the `local` names never leave this Mac.
- `llm-sidecar mac choose`: pick models once for both Macs. It works out where
  each belongs, downloads after one yes, and routing then prefers them.
- `llm-sidecar mac split MODEL`: when other apps leave neither Mac room for a
  model, oMLX runs half on each. Cut again each time to fit what is free.
  It refuses to set up over Wi-Fi unless `--wifi on`, and says how to give the
  cable an address oMLX accepts. A request with an image, `seed`, `logprobs` or
  `logit_bias` is not sent to a split. A reply cut off because the other Mac
  went away is an error, not a finished answer.
- For models too big for either Mac, EXO and oMLX now make room for each other.
- A request that arrives while oMLX is unloading the model waits for that
  instead of failing.
- `served_by` in `x_sidecar` when the second Mac answered. The dashboard and
  the phone app show it.
- The dashboard offers the `local` names, which stay on this computer.
- `local_only` on every MCP tool that is given text, a question or an address.
- `logit_bias` is passed on. It used to be dropped.

### Changed
- The model suggestions, after testing seven models again on harder questions:
  Gemma 4 26B for 24 GB, Qwen3.5 4B as the small one instead of Llama 3.2, and
  a slow model is not the first offer where a quick one is as good.
- A request to an EXO model while EXO is closed says so, instead of
  "connection refused".
- A stream that a local or cloud model breaks off ends in an `error` frame. It
  used to end in `finish_reason: "stop"`, as if the answer were whole.

### Fixed
- **MCP tools ignored `local_only`, and `model` where they have none**, without
  saying so: the text could go to a cloud model or the web.
- With `HTTP_PROXY` set, looking at a local server's models and applying a
  setting to the daemon handed their key to the proxy. Chats still follow the
  proxy, and `local_only` refuses them; `NO_PROXY=localhost,127.0.0.1` avoids it.
- `local_only` refuses a model that oMLX runs split across Macs, for chat,
  embeddings and ranking, and refuses when oMLX does not say.
- A tier pinned to `local`, `local-alt` or `local-code` sent the request to
  OpenRouter with that as the model. It now means what the name means.
- `/v1/embeddings` and `/v1/rank` did the same with those names. They now use the
  local embedding model. A name that is not a full id is refused, not sent.
- `local_only` in the body of `/ops/search` and `/ops/read-url` was ignored. It
  is now refused, as the header already was.
- A streamed reply without a token count carries the `x_sidecar` receipt, in its
  last frame.
- A bad address or port, a `claude-api-credit` that is not a number, and a file
  that is not text are refused in a sentence and not saved.
- The installers find Python 3.14.
- `config key --save` and `config clear-key` reach a running daemon, which kept
  using the old key.
- The phone app put the daemon's token in picture addresses, and so in the log.
  It now uses a key that opens pictures only.
- Settings from the environment, such as `LLM_SIDECAR_MODEL_FAST`, were written to
  the config file by the next save, and wiped the pins of other tiers.
- Settings changed at the same moment are all saved, and a key being cleared
  does not come back.
- A reply with no message in it, and a stream with nothing in it or a piece that
  cannot be read, are errors. They were taken for an answer.
- A setting of the wrong kind in the config file is ignored with a warning that
  names it. The daemon refuses one with a 400 and keeps what it had.
- `/v1/answer` said `grounded` for a model's `"false"`, and for a source that
  does not exist or is not a number.
- Message content that is neither text nor a list of parts is a 400.
- `whats_new` and `/changelog` cut wrapped items short and left out the actions
  of all but ten releases. `not_shown` says how many releases are not listed.
- The MCP server reports its version when a client connects.
- The dashboard asks for the token once, not three times.

## [0.16.0] — 2026-12-20

### Action required
- You send `free`, `cheap` or `best`, in `model` or `budget`, and expect the
  answer to stay on the machine: ask for `local` instead.
- You send `free` with a cloud key and rely on a local model when no free one
  works: add `"fallback": true`.
- You use `llm-sidecar phone`: run it again and change the address in the phone
  app (port 14001).

### Changed
- **Naming `free`, `cheap` or `best` now passes over a local pin** and chooses
  from OpenRouter. Before, a pinned model answered whatever budget was named.
  A request that names no budget behaves as before. To stay local, ask for
  `local`.
- `free` no longer falls back to a local model when there is a cloud key, unless
  the request sends `fallback`.
- A call that fails because a model has no room or is rate limited now answers
  503 with `Retry-After`.
- **`llm-sidecar phone` now serves on port 14001** (10000 + the local port)
  instead of 8443. Run it again, then change the address in the phone app.

### Fixed
- **`local_only` in the request body was ignored by streamed chat requests**
  (0.15.0). With `auto` or a tier, the request could go to a cloud model. The
  `X-Sidecar-Local-Only` header was not affected.
- **`phone` no longer takes a tailnet port from another app**, and `phone off`
  no longer removes one.
- A busy local port is reported by name, and overgrown service logs are trimmed
  when the daemon starts.

### Added
- `local`, `local-alt` and `local-code` model names, and `fallback`. An Ollama
  model loaded for `local-alt` is released afterwards if `local` runs elsewhere.
- `X-Sidecar-Error` header and `error.code` on streams. A local server's memory
  guard counts as `busy`, and its explanation is passed on.
- `model` and `local_only` on answer, verify and the `/ops` text jobs.
- `tier` on chat requests, `exclude_domains` on search, `local` in the
  embeddings receipt, `vision` in `/v1/models`, `local_alt_model` setting.
- In the library: `Sidecar(caller=...)`, `stream(local_only=True)`.
- `Makefile`, `uv.lock` and `scripts/omlx-service.sh`.

## [0.15.0] — 2026-12-19

### Added
- **`local_only`: keep a request on this machine.** For an app that promises
  its users nothing leaves their computer. Set `"local_only": true` on a chat,
  embeddings or rank request, send `X-Sidecar-Local-Only: 1` on any request, or
  use `with llm_sidecar.local_only():` in code. Your content then goes only to
  a model running here; otherwise the request is refused and says why. Refused:
  cloud and Claude models, web search and page reads, a model server on another
  machine, an EXO cluster, an Ollama cloud model, a proxied address, and images
  given by web address. With `auto`, a pin that isn't local is passed over.
  Replies carry `x_sidecar.local_only: true`, so a client can tell that the
  daemon is new enough to have applied it.

## [0.14.1] — 2026-12-19

### Fixed
- **Saving a setting no longer undoes others.** The daemon wrote its whole
  copy of the config, taken when it started, over the file: pinning a tier
  could revert a `code_model` edited or saved since. It now writes only the
  setting that changed.
- **Running the tests no longer writes to your usage log or caches.** Their
  paths are fixed at import, so redirecting the data directory missed them.

### Added
- **The usage log says which app asked.** Daemon requests record the calling
  program and the name of its folder (never the path), or the
  `X-Sidecar-Caller` header when a tool sends one. `llm-sidecar usage` lists
  them. Stored only in the local usage log.

## [0.14.0] — 2026-12-19

### Added
- **Local servers that speak the OpenAI API: oMLX, mlx-lm, mlx-vlm, LM
  Studio, llama.cpp.** Ollama was the only local runtime. `llm-sidecar local
  add NAME URL` declares another; its models are `local/<name>/<model>` and
  are treated like Ollama's everywhere: free and unbilled, first in line
  without a cloud key, ranked into tiers together with Ollama's, scored
  against memory by `llm-sidecar models`, listed by the daemon and the
  dashboard, usable as a locked tier. `local detect` reports what answers on
  the usual ports; nothing is routed to a server that was not added.
  `LLM_SIDECAR_LOCAL_SERVERS=name=url,…` does the same from the environment.
- **Tool calling through the daemon and the library.** `/v1/chat/completions`
  kept only each message's role and text and dropped `tools`, so an agent
  could not use the sidecar as its endpoint. Now `tools`, `tool_choice`,
  tool-call and tool-result messages, image parts, `stop`, `seed` and the
  sampling fields reach the model, and `tool_calls`, `finish_reason` and
  `reasoning_content` come back, streamed or not. `max_completion_tokens`
  is accepted. In Python: `complete(tools=[…])` returns `Completion.tool_calls`,
  and `stream()` yields `reasoning`, `tool_calls` and `finish` events. A
  request with tools is auto-routed only to models that accept them
  (OpenRouter's `supported_parameters`) and is never served from the cache.
- **`llm-sidecar bench`: measure the local models on this machine.** For
  each one that fits: seconds to load, seconds to the first token, prompt
  tokens read per second, tokens written per second, and three checks (an
  exact answer, a JSON schema, a tool call). Results are saved and used:
  `fast` orders local models by measured speed in place of the guess from
  size and name, a request with tools skips a model that failed the tools
  check, and `llm-sidecar models` shows the speed. `--quick` is load and
  speed only; `--show` prints what is saved. A model that was not in memory
  is unloaded again afterwards.
- **EXO clusters.** Added like any local server (`llm-sidecar local add exo
  http://127.0.0.1:52415`), and handled as what it is. Only the models it
  has downloaded are listed, not its catalogue of 120. A model EXO is not
  running is started on the first call (EXO answers 404 until it has an
  "instance"; the sidecar places one and waits for it). Whether a model
  fits is EXO's own answer for the whole cluster, so a model meant for two
  machines is not called too big for one.
- **`llm-sidecar local unload [MODEL]`** frees what a local server holds:
  oMLX unloads the model, EXO deletes the instance.
- **`llm-sidecar pull NAME`: download a model with the runtime that runs
  it.** An Ollama tag goes through `ollama pull`; a Hugging Face MLX repo
  into the Hugging Face cache (then oMLX is restarted, with a yes, since it
  lists models only at start); a GGUF repo through Ollama from the hub. The
  size is read from the hub or the registry first, and the download is
  refused if it will not fit in memory or on the disk unless `--force`.
  With no name it lists what fits this machine. Nothing downloads without a
  yes, or `--yes` where there is no terminal.
- **`llm-sidecar setup`: a guided first run**, and `llm-sidecar doctor`, the
  same checks with no questions. It looks at the machine and asks only about
  what is missing: a runtime (it finds Ollama and local servers, starts oMLX
  if installed, or offers to install Ollama), a model that fits your memory,
  an embedding model, an OpenRouter key or Claude subscription, SearXNG, the
  coding agent and its model, and starting at login. Every install or
  download is shown as a command and needs a yes; `--yes` takes the
  defaults, which never switch on anything that spends. It ends with one
  real call. `install.sh` runs it, and `status` points to it when there is
  nothing to route to.
- **Embeddings from a local server** (`/v1/embeddings`). An embedding model
  there is found the way Ollama's are, with the same task prefixes.
- **`llm-sidecar code --model local/<server>/<model>`**: the coding agent on
  a model served by oMLX or another local server, with no Ollama installed.
  `--no-thinking` / `code_thinking: false` asks the model not to reason
  before each step.
- The image engine and `code` ask a local server to unload its models when
  memory is short, where the server can (oMLX).
- **`docs/local-model-benchmarks.md`**: the measurements behind the model
  suggestions (seven models on MLX, oMLX and EXO, one laptop against two),
  with the test sets, scripts and raw results in
  `docs/benchmarks/2026-12-local-models/`. The scripts are kept as run and
  are not part of the package or its tests.

### Changed
- **Local models are probed one at a time.** A probe makes the runtime load
  the model; three at once loaded three, and on a machine that holds one
  each evicted the last. Cloud models are still probed three at a time.
- **`fast` ranks local models by the work done per token, not file size.** A
  model whose name gives its active parameters (`35B-A3B`) counts as that
  for the fast tier: measured, it writes five times as fast as a dense 27B
  that is smaller on disk. Other tiers still take the largest.
- **The cache told apart only messages, model, limit and temperature.** The
  same question asked with a JSON schema and then without got the cached JSON
  both times. The response format and `stop` are now part of the key;
  existing entries stay valid.
- A streamed request to the daemon ignored `response_format`.
- **A local model's size is remembered once a server has measured it.**
  Before loading, oMLX can only add up files: it estimated 34 GiB for a
  model that ran in 21, and the advisor called it too big. The measured
  size is kept and used afterwards.
- A local server's sizes are its own estimates until a model is loaded, and
  a server that lists ids only has them worked out from the name. Both are
  marked `~` in `llm-sidecar models` and `local`.

### Tested
- Live on an M3 Max, 36 GB:
  - **oMLX 0.8.7** (Qwen4-35B-A3B and Qwen3.8-27B, 4-bit): completions,
    streaming, `response_format`, classify, extract, summarise, embeddings
    and ranking, the daemon as an OpenAI endpoint, unload, `setup` and
    `doctor`, and Qwen Code 0.30.6 fixing three planted bugs and running
    the tests in 57 s.
  - **mlx-vlm 0.8.5** (Qwen3.6-35B-A3B 4-bit): listing, completions,
    streaming.
  - **llama.cpp** (Qwen3 1.7B): listing with its own size and context,
    completions, streaming, extract. Without the no-think fields the model
    spent 400 tokens reasoning and answered nothing; with them, 4 tokens.
  - **Ollama 0.40.24** beside oMLX: tiers across both, embeddings,
    thinking off, and `code --no-thinking` (Ollama accepts all three
    spellings).
  - **EXO 1.0.71**, one machine (Qwen3.6-35B-A3B 4-bit): listing, an
    instance started on the first call in 12 s, completions, streaming,
    tool calls, extract, `bench` (84 tok/s), unload. EXO does not enforce
    a JSON schema in `response_format`, which the benchmark's JSON check
    reports. Two machines were not run.
  - **Tool calling**: through the daemon to oMLX, and Qwen Code using the
    daemon as its endpoint (three planted bugs fixed, 34 s).
  - **`pull`**: one real 1.7 GiB MLX download with the oMLX restart; the
    Ollama and GGUF paths against the real registry and hub up to the
    download itself.
- **Not tested:** LM Studio and vLLM. Tool calling against OpenRouter or
  Ollama. `setup`'s install answers (Ollama, SearXNG, the service) were
  exercised with stand-ins, not for real. Windows was not run at all.

## [0.13.0] — 2026-12-18

### Added
- **`llm-sidecar code`: a coding agent on a local model.** Starts Qwen Code
  (`brew install qwen-code`) against Ollama with `qwen3.6:35b` by default:
  nothing leaves the machine and nothing is billed. It raises the model's
  context to 64K (Ollama's 32K default silently drops what does not fit),
  keeps Qwen Code's settings in the sidecar's folder with statistics,
  telemetry, update checks and catalogue downloads off, strips environment
  variables that would redirect it to a cloud provider, and unloads other
  Ollama models when memory is short. `--model`, `--context`, `--check`;
  `code_model` and `code_context` in the config.
- Model suggestions (`llm-sidecar models --suggest`) list current models:
  qwen3.6, north-mini-code, devstral-small-2, gpt-oss.

### Changed
- **The sidecar's calls to local thinking models ask them not to think**
  (`reasoning_effort: none`; `ollama_thinking: true` restores it). qwen3.6
  given 300 tokens spent all of them reasoning and answered nothing.
- A reply whose whole token budget went on reasoning is now an error that
  moves an auto-picked request to another model, rather than an empty
  answer printed as `None`.

### Action required
- `qwen3.6` needs Ollama 0.32.4 or later. If you run Ollama 0.9.x from
  Homebrew: `brew upgrade ollama`. The Homebrew service's name changes in
  that upgrade (to `sh.brew.ollama`); `brew services restart ollama` handles
  it.

## [0.12.1] — 2026-11-27

### Fixed
- **A CLI could change the settings of a daemon using a different config
  file.** `llm-sidecar config budget|tier|claude-cli|claude-api…` applies the
  change to the daemon on the configured port as well as the file; a CLI run
  with another home (a test, a second install) reached the main daemon and
  changed its budget. The CLI now says which config file it saved to, and a
  daemon using a different one refuses (409) and is left alone.

## [0.12.0] — 2026-11-26

The first release since 0.9.3. It also carries 0.10.0 and 0.11.0 (below),
which were never published on their own; read their **Action required**
sections too if you are upgrading from 0.9.x.

### Added
- **`claude-api/` provider: Claude through the Anthropic API, paid from API
  credits.** Max, Ultra and Team plans include a monthly credit grant; this
  spends it and never goes past it. The sidecar keeps a running total of
  each call's cost for the billing period and refuses a call before sending
  it if its worst case could pass 95% of the allowance
  (`claude_api_monthly_credit_usd`, default 100; `claude_api_reset_day`,
  default 1). A "credit balance is too low" reply stops the provider until
  the next period. Off by default and never auto-picked. Needs the
  `[claude-api]` extra and credentials from `ant auth login` or
  `ANTHROPIC_API_KEY`. Ids: `claude-api/haiku|sonnet|opus` or an exact id.
- **Allowances: what each provider has left.** `llm-sidecar allowances`,
  `GET /allowances`, the `allowances` MCP tool and a dashboard panel show
  OpenRouter spend, key limit and free-model requests left today; the Claude
  subscription's 5-hour and weekly usage windows; and API credit used
  against its allowance. Each figure is labelled live, last-seen or
  estimated.
- The phone app lists `claude-api/` models with the credit left.
- `llm-sidecar ask --model <id>`. The README showed this flag; it did not exist.
- **Default models for every provider.** The dashboard's Settings has a
  default-model picker per tier listing local, `claude/`, `claude-api/` and
  OpenRouter models; `llm-sidecar config tier <tier> <model|auto>` does the
  same from the shell. Tier locks used to offer local models only.
- A Claude API credits switch, allowance and renewal day on the dashboard.
- `delegate` over MCP takes an optional `model`.

### Changed
- **Settings changed on the dashboard are saved.** Budget, tier defaults
  and the Claude switches used to apply to the running daemon only and
  revert at the next restart. The OpenRouter key is still saved only when
  "remember" is ticked, and the dashboard now says where the key in use
  lives (saved on this machine, environment, or this session only).
- `llm-sidecar config budget|tier|claude-cli|claude-api…` also applies the
  change to a running daemon, rather than waiting for a restart.
- The dashboard chat's model list includes the Claude subscription and API
  credit models; it listed Ollama and OpenRouter only.
- **The phone app is faster.** The Android app's WebView no longer has a
  transparent background, which put it on Android's slow drawing path and
  made scrolling and typing lag. Pages are gzip-compressed (the app page goes
  from 97 KB to 27 KB over Tailscale), the page carries an ETag so a reopen
  costs one 304, and the browser version opens from its saved copy and
  refreshes behind it instead of waiting for the network.
- **The config file is owner-only.** It can hold an OpenRouter key and was
  created readable by every account on the machine. New saves are 0600, and
  an existing file holding a key is tightened the next time it is read.
- An end-to-end suite (`LLM_SIDECAR_E2E=1 pytest -m e2e`) starts real
  daemons, the CLI and the MCP server in a throwaway home, and checks
  settings persistence, the Host check, the token, path escapes, idle
  memory, and a clean install from the built wheel.
- `claude/` calls now read Claude Code's `stream-json` output for blocking
  calls too, which is how the subscription's usage windows and the
  credential each call used are seen. When the last reading says a window
  is used up, `claude/` fails at once with the reset time.
- A `claude/` call that Claude Code reports as billed to an API key (for
  example through an `ant auth login` sign-in, which stripping environment
  variables does not remove) is now recorded as real spend.
- When OpenRouter reports today's free-model requests used up, the `free`
  budget skips OpenRouter's free models and goes to local ones.

## [0.11.0] — 2026-11-26

### Added
- **SearXNG runs natively, no Docker.** `llm-sidecar searxng install` puts
  SearXNG in the sidecar's data directory (a git checkout, its own venv,
  and the same `granian` server the official container runs) and starts it
  at login through launchd, or a systemd user unit on Linux. Measured on a
  36 GiB Mac: ~150 MiB, against ~5 GiB for Docker Desktop's VM plus ~1.8
  GiB for Docker's own apps, to host a container using 172 MiB. Search
  also stops depending on another app being started: every reboot without
  Docker at login had quietly turned it off.

- `llm-sidecar searxng update` pulls the latest SearXNG and rolls back if
  the new version does not answer. SearXNG scrapes other sites and its
  engines break when they change; Docker hid updates behind `docker pull`.
  `searxng status` runs a real query and lists failing engines and why
  (CAPTCHA, timeout), and says when the checkout is over 30 days old.
- `llm-sidecar searxng uninstall [--purge]`, and `logs` for the native
  instance.
- **The daemon restarts SearXNG when it stops answering.** launchd already
  restarts a crashed process; this covers a wedged one or an unloaded
  service. At most once every five minutes.
- **Search says when it is not working.** `search()` still returns `[]` on
  failure, but now records it, and `search.health()` reports `ok`,
  `degraded` (on the DuckDuckGo fallback, or recent empty results) or
  `down`, with a sentence saying what to do. Shown on the dashboard, in
  `/searxng/status` (`health`, `native`), in `llm-sidecar searxng status`,
  and in the phone app's Web mode where the question is typed. Before
  this, a dead search engine looked like an answer with no sources.

### Removed
- **The Docker route for SearXNG**: `llm-sidecar searxng up` and `down`,
  the compose file, and the Docker/Podman detection. `/searxng/status` no
  longer reports `container` or `docker`.

### Action required
- **You ran SearXNG with `llm-sidecar searxng up`.** Remove the container
  (`docker rm -f llm-sidecar-searxng`), which frees port 8888, then run
  `llm-sidecar searxng install`. Your `settings.yml` is kept and reused.

## [0.10.0] — 2026-11-18

### Changed
- **Image generation now goes to the daemon, so one process owns the model.**
  Every caller — the CLI, the MCP server, the Python library, another repo —
  posts the job to the local service and does not load a model itself.

  This is what every other capability here already did. Chat and embeddings
  go to Ollama, which owns those weights. Images were the exception only
  because mflux is a library rather than a server, so whichever process
  called it paid the ~12 GiB: four MCP servers each answering an image
  request could hold four copies of the same model on one machine.

  With no daemon running it still works in-process, serialised by the
  machine-wide file lock, which is the fallback rather than the design.
  `GET /v1/images/status` and `images.status()` report
  `delegating_to_daemon` so a caller can tell which path it is on.

  A refusal from the daemon — a non-commercial profile, a missing reference
  — is re-raised as the same exception class and is **not** retried locally.
  Falling back on a refusal would mean `commercial=true` is enforced only
  when the service happens to be down.

### Added
- **The sidecar on your phone.** `llm-sidecar phone` puts the daemon on your
  Tailscale network with `tailscale serve` — never `funnel` — on its own
  HTTPS port, 8443, so it cannot replace anything already served on 443.
  Only your own signed-in devices can reach it; it refuses and undoes the
  setup if that port turns out to be on Funnel, which would make it public.

  The daemon serves a phone-first app at `/app/`: chat with any engine,
  grouped by where it runs (on the Mac, the Claude subscription, OpenRouter);
  web answers with their sources; image generation on the Mac's GPU; links
  and text shared from any app to summarise, ask about or fact-check; voice
  in and replies read aloud. It installs from Chrome with a Share entry, and
  like the dashboard it loads nothing from anywhere else.

  `mobile/` is an Android app around the same page. It adds the system
  speech recogniser, saving images to the gallery, links opening in their
  own apps, and an offline screen that retries when you come back.

- **`llm-sidecar image prepare --profile <name>`** saves an already-quantised
  copy of a profile's model, and later loads use it. mflux otherwise loads
  the full-precision weights and quantises them in memory, so both copies
  are resident at once: that is most of zimage-negprompt's 27.8 GiB peak.
  Same weights, same images, without the full-precision copy. Preparing
  costs the old peak once and waits for the memory. It then makes one image
  to measure the new peak, which the memory check uses from then on.
  Also `POST /v1/images/prepare`, and `prepared` in `/v1/images/status`.
- **A memory watchdog runs during every image job.** It reads macOS's
  memory pressure level and swap use once a second, without forking a
  process. If pressure stays critical or swap grows by more than 3 GiB
  during a job, the process holding the model exits on the spot: that
  releases all of its memory at once, launchd restarts the daemon, and
  image work pauses for 60 seconds. One failed image, not a panicked Mac.
  With that in place, `prepare` (and the first run of a freshly prepared
  model) may start with 80% of the peak free instead of all of it plus a
  margin. The full figure is close to unreachable on a 36 GiB Mac: macOS
  and login items hold ~10 GiB even after a restart.
- **Image requests wait for memory** (`wait_for_memory_s`, default 300)
  before refusing, because the callers that hit the limit are batch
  scripts that stop at the first error. The phone app passes 0.
- An idle model gives MLX's buffer cache back after a minute and keeps
  its weights. Idle, `standard` held 12.4 GiB of cache beside 3.2 GiB of
  weights.

### Action required
- **You call the daemon by a name other than `localhost`, `127.0.0.1`, `::1`,
  a `*.ts.net` name, or `host.docker.internal` / `host.containers.internal`**
  — a LAN hostname, a custom `/etc/hosts` entry, a reverse proxy that passes
  its own Host through. The daemon now checks the Host header and answers
  those with a 403 whose message names the fix. Test it with
  `curl -i http://<the-name-you-use>:4001/health`; if it is refused, add the
  name with `LLM_SIDECAR_HOSTS=name1,name2`. A daemon bound to `0.0.0.0` does
  not check, because binding every interface already says it is reachable by
  any name.

  The check exists because Tailscale delivers phone requests to 127.0.0.1,
  making the Host header the only thing that tells them apart — and because
  without it any web page could reach a loopback daemon by DNS rebinding,
  re-pointing its own domain at 127.0.0.1.
- **You call the Python library or the CLI with `out_dir` pointing somewhere
  the daemon cannot write.** The job now runs in the daemon's process, so
  the image is written by the daemon's user with the daemon's file-access
  permissions, not yours. On macOS this bites with privacy-protected
  folders: a service installed under launchd may have no access to
  `~/Documents`, `~/Desktop` or `~/Downloads` even though your shell does.
  Test it by generating one image into your real output directory with the
  service running; if it fails where it used to work, grant the service
  Full Disk Access or write somewhere outside those folders.
- **You import `llm_sidecar` and relied on image generation happening in
  your own process** — to pre-warm the engine, to read MLX memory figures
  after a call, or to measure the engine itself. Those now describe a
  process that never loaded a model. Pass `allow_daemon=False` to
  `images.generate()` to force the local path. (`llm-sidecar image bench`
  already does this, because it measures the engine.)

### Fixed
- **Image jobs could crash the whole Mac.** A profile that fits "tight"
  (zimage-negprompt: ~28 GiB on a 36 GiB machine) was allowed to load
  whatever else was running, with only a log warning. Beside a browser,
  Ollama and Docker that starved macOS of memory until its watchdog
  restarted the machine (twice, 18 and 25 Nov). Now, when a job is next
  in the queue, the engine checks the memory free at that moment. If there
  is not enough it asks Ollama to unload its models, and if there is still
  not enough it refuses with `MemoryBusy`: HTTP 503 with `Retry-After`,
  re-raised as `images.MemoryBusy` for library callers. **A pipeline that
  treated every non-200 as fatal should retry on 503.**
- **After a GPU timeout, the next job went into a broken engine.** A Metal
  command-buffer timeout leaves MLX unusable in that process. The engine
  now unloads the model, refuses image work for 60 seconds
  (`MemoryBusy`), and, when it runs as the launchd service, exits so
  launchd starts a clean process. The job that hit the fault gets
  `EngineFault` (503). Other requests in flight at that moment are cut
  off too.
- **"There is no Stream(cpu, N) in current thread"**: 35 image jobs failed
  with this. MLX streams belong to one thread, and the server ran each
  request on whichever worker thread was free, so a model built on one
  thread was later used from another. All MLX work now runs on a single
  dedicated thread.
- **An idle model was only unloaded when someone polled status**, so a
  daemon nobody polled could keep 27 GiB resident indefinitely. A timer
  now unloads it, and a model that takes more than 60% of usable memory
  goes after 1 idle minute instead of 10.
- The test module had 21 duplicated test definitions from a bad edit, and
  because Python keeps the last definition of a name, the copies that ran
  were the stale ones. One of them had no isolation from the local service,
  so running the suite on a machine with the daemon up posted real
  generation jobs to it and then blocked on a 1800s timeout. Deduplicated,
  and the fixture that drives images now pins `daemon_available` to False.

## [0.9.3] — 2026-11-18

### Fixed
- **The install instructions on PyPI were not usable.** The README is the
  PyPI description, and it told people to run `/path/to/venv/bin/python` — a
  placeholder nobody can paste and no directory can parse. Both documented
  launch paths are now real commands, verified from a clean install:
  `uvx --from llm-sidecar llm-sidecar-mcp` with nothing installed first, or
  `llm-sidecar-mcp` after `pipx install llm-sidecar`.
- The README listed 12 MCP tools when there are 17 — the four image tools
  and `whats_new` were missing, and had been for three releases. A reader
  cannot tell a short list from a complete one, so a test now fails if a
  tool exists that the README does not name, or if the stated count drifts.
- `USING.md`'s MCP registration command had a hardcoded path into one
  machine's home directory.

### Added
- Tests for the surfaces a consumer touches: every MCP tool is driven with
  its real signature while everything underneath fails, asserting it returns
  an error rather than raising at an agent; `changes` degrades honestly when
  the changelog is missing; and `images.generate` is covered without mflux.
- A writeup of the image benchmarking in `docs/`, including the result that
  contradicted the design — a cache cap *below* the working set was the
  slowest setting measured.

### Changed
- The scheduler tests no longer assert a grouping count across racing
  threads. That failed on one CI runner and passed everywhere else, which is
  a flaky test rather than a flaky scheduler — and a red check on the default
  branch shows up on directory listings as "tests failing".

## [0.9.2] — 2026-11-18

### Added
- **Listed in the MCP Registry.** `llm-sidecar-mcp` is a dedicated console
  script for the MCP server: an MCP client installing a PyPI package runs the
  console script with no arguments, and the multi-command CLI exited with an
  argparse error on that, which is a poor first run. `llm-sidecar mcp` still
  works and is unchanged.
- The README carries the `mcp-name` marker the registry uses to verify PyPI
  ownership, and `server.json` describes the server for publication. A test
  keeps the two in agreement, because a broken marker is only noticed at the
  next publish.

## [0.9.1] — 2026-11-18

0.9.0 was tagged but never published: its build failed, so nothing reached
PyPI. 0.9.1 is the first release carrying the change-discovery feature
described under 0.9.0 below.

### Fixed
- **The release build failed on the changelog it was meant to ship.**
  `python -m build` builds the sdist and then builds the wheel *from inside
  it*, so `CHANGELOG.md` — force-included into the wheel but absent from the
  sdist's file list — came back as "Forced include not found". Local
  verification had used `python -m build --wheel`, which goes straight from
  the source tree and cannot see the problem.
- CI now builds sdist and wheel the way the release does, installs the wheel
  and asserts it serves a non-empty changelog. A packaging mistake fails a
  pull request instead of a release.

## [0.9.0] — 2026-11-18

### Added
- **Consumers can ask what changed instead of being told.** A consumer pins
  assumptions — profile names, defaults, what a parameter means, where files
  land — and those go stale. Telling each one by hand does not scale and, in
  practice, gets skipped: this project renamed a profile and left an MCP tool
  advertising the old name for two releases.

  Three ways in, all reading one source of truth (CHANGELOG.md, now shipped
  inside the wheel rather than duplicated):

  - `whats_new(since="0.7.0")` — an MCP tool. `since` is the version *you*
    integrated against, not the one running.
  - `changelog://llm-sidecar` — an MCP resource, for clients that prefer
    resources to tools.
  - `GET /changelog?since=0.7.0` — for consumers that are not MCP clients.

  The field that matters is `action_required`, drawn from a release's
  **Action required**, **Breaking** or **Removed** sections. It is empty when
  upgrading is enough, so "something changed" and "you must do something" are
  distinguishable without reading prose.

  The server's MCP instructions now tell an agent to call `whats_new` when
  the version it connects to differs from the one it integrated against.
  That is the only place the habit can be planted without a human relaying
  it.

### Action required
Three behaviours were corrected in 0.7.1. Code written against the old
behaviour still runs, and now produces the wrong result. Check whether any
of these describe your integration:

- **You rename image files after generation.** Output is
  `<out_dir>/<stem>_<seed>.png`; it always was. If you renamed afterwards to
  get a name of your own, send `filename` instead and the service writes
  exactly that. Renaming on top of `filename` will fight it.
- **You scale `resolution` before sending it to `upscale`.** It sets the
  **short** edge — `scale = resolution / min(width, height)` — and always
  did; the documentation said "long edge" and was wrong. If you halved or
  doubled the value to compensate, stop: the behaviour did not change, only
  its description, so the compensation is now a second error.
- **You force upscales to regenerate.** The skip-if-unchanged digest ignored
  `resolution`, so a second upscale of one image at a different size was
  wrongly skipped. It is covered now. If you pass `skip_existing: false` or
  vary the seed purely to defeat that, you can stop and let the digest work.

None of these affect you if you take the response's `path` as authoritative
and do not post-process names or sizes.

## [0.8.1] — 2026-11-18

### Fixed
- **The `list_image_profiles` MCP tool advertised a profile that no longer
  exists.** Its docstring still read "named for intent (draft, fast,
  cinematic, characters-consistent)" two releases after `draft` became
  `zimage-negprompt`. An agent following that would ask for a profile the
  service refuses — and nothing caught it, because the data the tool
  *returns* was always correct and only the prose was wrong. A test now
  fails if a retired profile name appears in any image tool's docstring.
- The `zimage-negprompt` note still said "~31 GiB" after the peak was
  measured at 27.8 and the field corrected to 28.
- The `upscale` profile note now states that `resolution` sets the short
  edge, where a caller choosing a profile will actually see it.

## [0.8.0] — 2026-11-18

### Added
- **The image queue prefers whatever model is already loaded.** Strict
  first-come-first-served had a pathological case that was measured, not
  theorised: with two consumers using the daemon with different profiles,
  the log showed a construct and an unload on *every single generation* —
  klein-edit, unload, z-image-turbo, unload, klein-edit, unload. Each swap
  is a model reload, and for Z-Image that alone costs about 40s (117s cold
  against 76s warm).

  Both consumers had been told to "order your batch by profile", which
  cannot work: neither can see the other's queue.

  Now the oldest waiter needing the resident model goes first, with
  fairness bounded rather than hoped for — a request overtaken three times
  goes next whatever is loaded. Twelve strictly alternating jobs went from
  11 model swaps to 3.

  Affinity is keyed on the model rather than the profile, so
  `characters-consistent` and `lineart` are affine and swap nothing.

  Two honest limits: this orders work inside the daemon, and a library-mode
  caller in another process is still serialised by the file lock, which has
  no priority; and `GET /v1/images/status` now reports
  `queue: {waiting, busy, served, model_swaps, overtakes}` so thrashing is
  visible instead of being something you have to go and measure.

## [0.7.1] — 2026-11-18

Three bugs reported by a consumer producing a real picture book, all of
which they had to work around.

### Fixed
- **The skip-if-unchanged digest ignored `resolution`.** For `upscale` that
  is the only parameter which changes the output — width and height come
  from the profile and mean nothing — so re-upscaling one image at a
  different resolution hashed identically to the first and was skipped as
  already current. A stale upscale silently survived.
- **`filename` was accepted and ignored by the running server.** It was
  added after 0.7.0 was tagged, and the daemon runs the released package,
  so the field was dropped without a word. Shipping it is the fix.

### Changed
- **`resolution` is documented as the short edge, which is what it has
  always been.** mflux scales by `resolution / min(width, height)`; this
  project's docs said "long edge", which sent a consumer's first upscales
  to 3840 px wide. The behaviour matches mflux's own CLI and is unchanged —
  only described correctly, in the CLI help, the MCP tool and USING.md.

## [0.7.0] — 2026-11-17

### Added
- **The `claude/` provider.** A Claude subscription as a third backend,
  alongside Ollama and OpenRouter, by running the Claude Code CLI locally —
  no API key and no per-token bill. `llm-sidecar config claude-cli on`, then
  `claude/haiku`, `claude/sonnet`, `claude/opus`, or any name
  `claude --model` accepts. Works through the library, the daemon
  (`/v1/chat/completions`, streaming included), the MCP server, the CLI and
  the dashboard.

  Off by default even where the CLI is installed, and never auto-picked by
  `budget`. Ollama costs nothing to call; a subscription costs an allowance
  the sidecar cannot see, so it is only used when named or locked to a tier.

  Each call is one `claude -p` subprocess with its agent capabilities
  removed: `--tools ""`, `--safe-mode`, `--strict-mcp-config`,
  `--no-session-persistence`. The prompt goes in on stdin rather than argv,
  so it does not appear in `ps`.
- `GET /claude-cli/status`, `POST /config/claude-cli`,
  `llm-sidecar config claude-cli on|off`, and `Sidecar.claude_cli_check()`.
- `Usage.notional_cost_usd` — what a call would have cost on metered
  pricing, kept separate from what it actually cost.

### Added — images
- **Local image generation**, as the optional `[images]` extra. Profiles
  rather than model names: `draft`, `fast`, `cinematic`,
  `characters-txt2img`, `characters-consistent`, `kontext-edit`, `lineart`,
  `upscale`. Available through the library, `llm-sidecar image gen`, the
  daemon (`/v1/images/generate`, `/v1/images/profiles`, `/v1/images/status`)
  and three MCP tools, so Claude Code can make images from any repo on the
  machine without that repo carrying mflux.

  Replaces five separate integrations that had drifted to three mflux
  versions, two repos importing another repo's virtualenv, a model reload
  per image, per-directory locks that could not stop two repos competing,
  and five provenance formats.

  - One model resident at a time, swapped on demand, dropped after 10 idle
    minutes. `draft` peaks near 31 GiB, so holding two is what makes a 36 GiB
    machine swap.
  - A machine-wide lock taken through a file, because the daemon and a
    library-mode caller in another repo are different processes.
  - The service owns output naming — `<stem>_<seed>.png`, never overwriting.
  - A manifest beside each image with the request, model, mflux version,
    licence and a digest over everything that changes the pixels, including
    the *contents* of reference images rather than their paths.
  - Licences enforced before anything loads: `commercial` defaults to true,
    so the non-commercial profiles are refused unless a caller opts out.
  - A memory guard that refuses rather than swaps, reusing the same
    `hardware` module the model picker uses.

  `[images]` is deliberately not part of `[all]`: mflux is Apple-Silicon-only
  and pulls several GB, and `install.sh` runs `pip install -e ".[all]"`.
  Everything imports mflux lazily, so the package installs, imports and tests
  cleanly on Linux and Windows, where the HTTP routes answer 501 with an
  explanation.

### Fixed — image generation speed
- **MLX's buffer cache was uncapped**, which made 1024x1024 generation
  unpredictable: 22.5s to 77.6s across runs on a machine that started 92%
  free, with the cache growing to 16.2 GiB beside 3.2 GiB of live weights.
  mflux's CLI caps it through `CallbackManager`; driving the Python classes
  directly skips that. The two ways of driving mflux have different costs —
  in-process callers get the uncapped cache, CLI-per-image callers get a
  model rebuild on every prompt — and a resident model behind a capped cache
  avoids both.

  The size turned out to matter more than the fact of capping. Four runs
  each, where a generation peaks at 11.9 GiB:

  | cap | times |
  |---|---|
  | uncapped | 22.5 - 77.6s |
  | 4 GiB | 35.8 - 48.7s |
  | 8 GiB | 31.8 - 40.3s |
  | 12 GiB | 23.1 - 23.9s |

  A cap *below* the working set makes MLX release and re-acquire memory
  mid-generation, and that churn costs more than the paging did — 4 GiB was
  slower than no cap at all on its good runs. The cap is now the profile's
  peak plus 15%, raised automatically when a generation peaks higher than
  estimated. End to end through the engine: 22.6 - 25.9s.

  Two things that looked right and were not: clearing the cache after every
  image (a zero cap, the worst case above) and mflux's own `MemorySaver`,
  which caps the cache but also evicts the text encoder — and since FLUX.2
  keeps no prompt cache, that rebuilds the model per prompt for about 20s of
  tax on every image.
- `image bench` times four runs and prints each. A two-run bench called the
  uncapped build faster and missed the cliff entirely.
- Memory-tight profiles now warn. `draft` needs ~31 GiB against ~33 usable
  on a 36 GiB Mac; the cache cap cannot help when the working set alone
  nearly fills RAM.

### Fixed
Three bugs found by running the thing rather than reasoning about it:
- **2480 prompt tokens per call.** `--system-prompt` *replaces* Claude Code's
  own; omitting it carried the full coding-agent framing into every
  completion. Measured at 2480 tokens for "Say OK." against 2 with a minimal
  default in place — a thousandfold overhead charged to the user's allowance,
  and the wrong framing for a general-purpose call. A default system prompt
  is now always sent.
- **Duplicated streamed output.** The CLI emits incremental deltas *and* the
  finished assistant message carrying the same text; reading from whichever
  shape appeared returned "12345" as "1234512345". Deltas win now, with the
  whole message kept only as a fallback.
- **Phantom spend in the ledger.** The CLI reports a metered-API equivalent
  cost even on a subscription ($0.00057 for a live Haiku call), which would
  have made `llm-sidecar usage` overstate a bill nobody owed. Recorded as $0
  when `claude_cli_use_subscription` is on — which is knowable for certain,
  because that setting strips `ANTHROPIC_API_KEY` from the child process.

### Changed
- The pretest token ceiling is 512, not 10. Reasoning models spend their
  allowance thinking before writing any content, so a 10-token cap failed
  models that work and could leave `free` with nothing.

## [0.6.0] — 2026-08-20

Four gaps reported by a consumer building against it, all confirmed against
real code before being acted on.

### Added
- **Embeddings.** `sc.embed()`, `sc.similarity()`, `sc.rank()`, and
  `POST /v1/embeddings` in OpenAI's response shape plus `POST /v1/rank`. The
  motivating case was a suitability score implemented as
  `text.includes(keyword)` — substring matching is not similarity.
- **Schema-constrained output.** `sc.complete(schema=...)` and a
  `response_format` passthrough on the daemon. Routed to the provider, which
  enforces it at decode time, rather than asking a model nicely and parsing
  whatever comes back.
- **CORS**, configurable via `LLM_SIDECAR_CORS_ORIGINS`, closed by default.

### Fixed
- The embedding picker could never see an embedding model:
  `catalogue.ollama_models()` filters anything matching "embed" as
  specialised, which is right for chat routing and exactly wrong here.

### Notes
- Task prefixes are applied automatically per model family. nomic-embed-text
  ranks *wrongly* without them — measured, same texts, same model: "C++
  embedded engineer" 0.460 above "5 years Django and FastAPI" 0.419 without,
  Django leading at 0.470 with.
- Embeddings refuse rather than falling back to a chat model, for the same
  reason: wrong rankings are undetectable downstream.
- A quality/speed hint already exists and needed no new API — `tier`
  (fast/balanced/powerful) and `budget` (free/cheap/best) are separate axes,
  both settable per call and over HTTP.

## [0.5.2] — 2026-08-12

### Fixed
- **`fast` was picking the largest local model.** The local candidate list is
  sorted largest-first and every tier took the first entry, so tier was
  ignored entirely for Ollama — "fast" selected a 19 GB 32B, the slowest model
  on the machine. Since `verify`, `summarise`, `classify` and `extract` all
  ask for the fast tier, every bulk operation was running on the biggest model
  available. Tier now maps to size locally.

### Added
- `llm-sidecar models --suggest` — what to pull, scored against your memory.
  The advisor could only rank models you already had, which is no help when
  you have none; that path now prints suggestions and an `ollama pull` line.
- `llm-sidecar models` shows which models are loaded in RAM. `ollama list` and
  `ollama ps` answer different questions and the difference confuses people.

## [0.5.1] — 2026-08-12

### Fixed
- README install block could not be copy-pasted. zsh's `interactive_comments`
  is off in many setups, so a trailing `# once, if you don't have pipx` was not
  a comment — the apostrophe in "don't" opened a quote and the terminal hung on
  `cmdand quote>`. Copy-pasteable blocks no longer carry inline comments, and a
  test now parses every one of them in a shell configured that way.

### Added
- A troubleshooting section for `command not found: pip` and
  `externally-managed-environment` — the two things a new user hits first, and
  the reason the install instructions say pipx rather than pip.

## [0.5.0] — 2026-08-12

Install and first-run fixes. Everything in this release came from watching an
actual install fail.

### Changed
- **`pip install llm-sidecar` now installs everything.** The base package was
  httpx alone, with the daemon, search and MCP behind extras — so the default
  install produced a command whose main subcommands died with a raw
  ModuleNotFoundError. The extras still exist as no-ops so old instructions
  keep working.

### Added
- `llm-sidecar service install` — writes a launchd agent or systemd user unit
  so the daemon starts at login and restarts on failure. `uninstall` and
  `status` too.
- `llm-sidecar config key <KEY> --save`, `config budget`, `config show`,
  `config clear-key`. Setting a key previously needed the daemon running and a
  curl command.
- Python 3.14 in CI. pipx picked it by default on a real machine and nothing
  had ever tested it.

### Fixed
- `service install` refuses when the executable sits in `~/Documents`,
  `~/Desktop` or `~/Downloads`. macOS keeps those behind a privacy prompt that
  background services never receive, so the agent died at startup and
  KeepAlive restarted it forever. It now explains and points at pipx.
- The generated launchd plist sets `ThrottleInterval`, so a genuine crash is
  visible in the log rather than drowned by restarts.
- `config key` without `--save` exits non-zero and says why, instead of
  reporting success for something that vanishes when the process exits.

## [0.4.0] — 2026-08-12

First public release.

### Added
- **`answer()`** — grounded question answering. Searches, reads the top pages
  in full, answers from those pages only, with citations. Reports when the
  sources don't settle the question rather than guessing.
- **Dashboard** at `http://localhost:4001` — status, settings (API key,
  budget, tier locks), a chat panel with per-reply cost receipts, and every
  capability in a Tools tab. One HTML file, no build step, no external
  requests. Opt out with `--no-ui`.
- **OpenRouter web retrieval** — `answer(via="openrouter")` and
  `complete(web=True)`. Billed per result, never a default.
- **One-command SearXNG** — `llm-sidecar searxng up`.
- `install.sh` / `run.sh` and Windows equivalents.
- `complete_many()`, `acomplete()`, `complete_json()`.
- CLI: `answer`, `models`, `usage`, `sum`, `cache`, `searxng`.
- Published to PyPI; tagged releases publish via OIDC, no token stored.

### Changed
- Model preference is now expressed as **families** rather than exact ids.
  Exact ids rotted fast — of nine curated free picks, one still existed a few
  months later, because every version bump silently dropped an entry.
- Terminology: "judge" is now "verify", "pinned" is now "locked". Both were
  undefined jargon that had leaked into the UI.
- The daemon accepts `budget` as its own field: `model` can only carry one
  axis, so "powerful and best" was previously unsayable.

### Fixed
- Every file read and write now declares `encoding="utf-8"`. The locale
  default is cp1252 on Windows, which mangled the dashboard HTML.
- Provider errors arriving as HTTP 200 with an `error` body now raise, so
  routing rotates instead of returning an empty completion as a success.
- Streamed calls were invisible to the usage ledger and carried no cost
  receipt.
- Tier resolution is cached per **tier and budget**; a `free` request could
  previously poison a later `best` one.
- `:batch` and `:online` model variants are excluded from routing — both pass
  a probe and then behave wrongly.

## [0.1.0] – [0.3.0]

Development history, before the project was public. Core routing and verified
model picking, conversations, caching, usage ledger, hardware advisor,
structured operations, and an efficiency pass. See the commit log.
