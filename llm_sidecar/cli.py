"""Command line entry point.

    llm-sidecar setup            # guided first run: asks what it needs to
    llm-sidecar doctor           # the same checks, no questions
    llm-sidecar serve            # OpenAI-compatible daemon on :4001
    llm-sidecar mcp              # MCP server on stdio
    llm-sidecar status           # what's configured and reachable
    llm-sidecar ask "question"   # one-shot completion
    llm-sidecar answer "question"  # grounded answer with citations
    llm-sidecar verify "claim"   # fact-check with citations
    llm-sidecar models           # local models scored against this machine
    llm-sidecar pull NAME        # download a model (Ollama tag or Hugging Face repo)
    llm-sidecar bench            # measure them: load time, speed, tool calling
    llm-sidecar local            # local servers (oMLX, LM Studio…): list, detect, add
    llm-sidecar mac choose       # pick models once, for both Macs
    llm-sidecar mac split NAME   # have both Macs share a model neither has room for
    llm-sidecar mac              # a second Mac running oMLX, for when this one is full
    llm-sidecar usage            # what you have spent
    llm-sidecar sum FILE         # summarise a file
    llm-sidecar searxng install  # run SearXNG natively at login, for better search
    llm-sidecar config key KEY   # save your OpenRouter key
    llm-sidecar service install  # run at login, restart on failure
"""

from __future__ import annotations

import argparse
import json
import math
import sys


def _status() -> int:
    from . import Sidecar

    sc = Sidecar()
    s = sc.status()
    hw = s["hardware"]
    def short(mid: str) -> str:
        # ollama/<model>, or local/<server>/<model> shown as <model> (<server>)
        if mid.startswith("local/"):
            srv, _, name = mid[len("local/"):].partition("/")
            return f"{name} ({srv})"
        return mid.split("/", 1)[1]

    usable = ", ".join(short(m["id"]) for m in s["local_models"] if m["verdict"] == "fits")

    print(f"version        : {s['version']}")
    print(f"cloud key      : {'set' if s['cloud_configured'] else 'not set (local only)'}")
    print(f"budget         : {s['default_budget']}")
    hint = "" if s["search_provider"] == "searxng" else "   (`llm-sidecar searxng install` for better search)"
    print(f"search         : {s['search_provider']}{hint}")
    print(f"machine        : {hw.get('chip') or hw['system']} · {hw.get('total_ram_gib', '?')} GiB")
    print(f"local (fits)   : {usable or 'none'}")
    tight = [m['id'] for m in s['local_models'] if m['verdict'] != 'fits']
    if tight:
        print(f"local (won't)  : {', '.join(short(t) for t in tight)}")
    for srv in s.get("local_servers") or []:
        state = (f"{srv['models']} models" + (f", {srv['loaded']} in memory" if srv["loaded"] else "")
                 if srv["running"] else "not running")
        print(f"local server   : {srv['name']} · {srv['url']} · {state}")
    if s.get("second_mac"):
        print(f"second Mac     : {s['second_mac']['message']}")
    cc = s.get("claude_cli") or {}
    if cc.get("enabled"):
        print(f"claude/ (CLI)  : on · {', '.join(cc.get('models') or []) or 'no binary found'}")
    elif cc.get("installed"):
        print("claude/ (CLI)  : installed but off   "
              "(`llm-sidecar config claude-cli on` to use your subscription)")
    ca = s.get("claude_api") or {}
    if ca.get("enabled"):
        print(f"claude-api/    : on · {ca.get('detail', '')}")
    elif ca.get("credentials"):
        print("claude-api/    : credentials found but off   "
              "(`llm-sidecar config claude-api on` to use API credits)")
    c = s["cache"]
    print(f"cache          : {c['completions']} completions, {c['searches']} searches "
          f"({c['bytes'] / 1024:.0f} KiB)")
    u = s["usage_30d"]
    print(f"last 30 days   : {u['calls']} calls, ${u['cost_usd']:.4f}, {u['total_tokens']:,} tokens")
    print(f"daemon would be: http://{sc.config.daemon_host}:{sc.config.daemon_port}/v1")

    if not s["cloud_configured"] and not s["local_models"] and not cc.get("models"):
        print("\nNothing to route to. `llm-sidecar setup` walks through it, or any "
              "one of these fixes it:", file=sys.stderr)
        print("  install Ollama                      (local, free)", file=sys.stderr)
        print("  llm-sidecar local add NAME URL      (oMLX, LM Studio, mlx-lm…; local, free)",
              file=sys.stderr)
        print("  set OPENROUTER_API_KEY              (cloud)", file=sys.stderr)
        print("  llm-sidecar config claude-cli on    (your Claude subscription)",
              file=sys.stderr)
        return 1
    return 0


def _models(args) -> int:
    from . import Sidecar

    rows = Sidecar().local_models(context_tokens=args.context)

    if not rows or args.suggest:
        from . import hardware

        if not rows:
            print("No local models installed.\n")
        picks = hardware.suggest(context_tokens=args.context)
        if not picks:
            print("Could not read this machine's memory, so no suggestions.", file=sys.stderr)
            return 1
        hw = hardware.probe()
        print(f"Your machine ({hw.get('chip') or hw['system']}, "
              f"{hw.get('total_ram_gib', '?')} GiB) could run:\n")
        mark = {"fits": "✓", "tight": "~"}
        for r in picks:
            print(f"  {mark.get(r['verdict'], '?')} {r['name']:<20} {r['size_gib']:5.1f}G  {r['why']}")
        print(f"\n  ollama pull {picks[0]['name']}")
        print("\nThese are Ollama tags. Models served by oMLX, LM Studio or mlx-lm are"
              "\nlisted once the server is added: llm-sidecar local detect")
        print("\n✓ comfortable   ~ tight, will be slow under memory pressure")
        return 0 if rows else 1
    mark = {"fits": "✓", "tight": "~", "too_big": "✗", "unknown": "?"}
    # Ids, so a row can be pasted into --model. Served models have long ones.
    width = max(26, max(len(r["id"]) for r in rows))
    from . import bench
    speeds = bench.speeds()
    print(f"{'':2} {'MODEL':<{width}} {'SIZE':>8} {'NEEDS':>7}  {'PARAMS':>6}  {'QUANT':<8} STATE")
    estimated = False
    for r in rows:
        state = "loaded" if r.get("loaded") else ""
        if r["id"] in speeds:
            state = f"{speeds[r['id']]:.0f} tok/s" + (", loaded" if state else "")
        # "~" marks a size worked out from the model's name: the server
        # lists ids only.
        est = "~" if r.get("size_estimated") and r["size_gib"] else " "
        estimated = estimated or est == "~"
        size = f"{est}{r['size_gib']:6.1f}G" if r["size_gib"] else "       ?"
        print(f"{mark[r['verdict']]:2} {r['id']:<{width}} {size} {r['needs_gib']:6.1f}G"
              f"  {r['parameter_size']:>6}  {r['quantization']:<8} {state}")
    print(f"\n✓ fits  ~ tight  ✗ too big  ? size unknown   (at {args.context:,} token context)")
    if estimated:
        print("~ before a size: the server's estimate, or worked out from the model's name.")
    print("All of them are usable. \"loaded\" means it is in memory now and answers")
    print("immediately; the rest cost a load first. Ollama unloads after ~5 idle minutes.")
    if not speeds:
        print("Speeds are not measured yet: llm-sidecar bench")
    return 0


def _pull(args) -> int:
    from . import config as config_mod, pull, setup

    cfg = config_mod.load()
    if not args.model:
        picks = pull.suggestions(cfg)
        if not picks:
            print("Nothing to suggest: no runtime found to download for. See: llm-sidecar setup",
                  file=sys.stderr)
            return 1
        hw = pull.hardware.probe()
        print(f"For this machine ({hw.get('chip') or hw['system']}, "
              f"{hw.get('total_ram_gib', '?')} GiB):\n")
        mark = {"fits": "✓", "tight": "~"}
        width = max(len(r["name"]) for r in picks)
        for r in picks:
            print(f"  {mark.get(r['verdict'], '?')} {r['name']:<{width}} {r['size_gib']:5.1f}G"
                  f"  {r['runtime']:<6}  {r['why']}")
        print(f"\n  llm-sidecar pull {picks[0]['name']}")
        print("\n✓ comfortable   ~ tight. Any Ollama tag or Hugging Face repo works, not only these.")
        return 0
    # Without a terminal there is nobody to ask, and a download of tens of
    # GB is not a default: it has to be asked for with --yes.
    mode = "yes" if args.yes else "ask" if sys.stdin.isatty() else "check"
    ui = setup.UI(mode)
    code = pull.run(args.model, cfg, ui, force=args.force)
    if mode == "check" and ui.later:
        print("\nNot downloaded: there is no terminal to ask on. Add --yes.", file=sys.stderr)
    return code


def _bench(args) -> int:
    from . import bench, config as config_mod, local

    cfg = config_mod.load()
    if args.show:
        saved = bench.results()
        if args.json:
            print(json.dumps(saved, indent=2))
            return 0
        if not saved:
            print("Nothing measured yet. Run: llm-sidecar bench")
            return 1
        _bench_table(saved)
        return 0

    names = bench.targets(cfg, args.models, everything=args.all)
    if not names:
        print("No local model to benchmark. See: llm-sidecar setup", file=sys.stderr)
        return 1
    print(f"Benchmarking {len(names)} model(s), one at a time. Each is loaded, timed and, "
          "if it was not\nalready in memory, unloaded again. A large model takes a minute "
          "or two.\n", file=sys.stderr)
    # What is in memory goes first, while it still is: loading another
    # model can make the server drop it.
    held = [n for n in names if bench._is_loaded(n, cfg) and local.is_local(n)]
    names = held + [n for n in names if n not in held]
    done = {}
    for name in names:
        print(f"  {name} …", file=sys.stderr, flush=True)
        done[name] = bench.run_one(name, cfg, quick=args.quick)
    dropped = [n for n in held if not bench._is_loaded(n, cfg)]
    if dropped:
        print(f"\n  {', '.join(dropped)} was in memory before this and the server has "
              "dropped it\n  to make room; its next call loads it again.", file=sys.stderr)
    if args.json:
        print(json.dumps(done, indent=2))
    else:
        print(file=sys.stderr)
        _bench_table(done)
        print("\nSaved. `fast` now picks by the measured speed, and a request with tools "
              "skips a\nmodel that failed the tools check. Run again after changing models "
              "or runtimes.")
    return 0 if any("error" not in r for r in done.values()) else 1


def _bench_table(rows: dict) -> None:
    def num(v, unit, digits=0):
        return f"{v:.{digits}f}{unit}" if v is not None else "–"

    width = max(26, max(len(k) for k in rows))
    print(f"{'MODEL':<{width}} {'LOAD':>7} {'FIRST':>7} {'READS':>11} {'WRITES':>10}  CHECKS")
    for name, r in sorted(rows.items(), key=lambda kv: -(kv[1].get("tok_s") or 0)):
        if "error" in r:
            print(f"{name:<{width}} failed: {r['error']}")
            continue
        checks = r.get("checks")
        shown = "  ".join(f"{k} {'✓' if ok else '✗'}" for k, ok in checks.items()) if checks else "–"
        print(f"{name:<{width}} {num(r.get('load_s'), 's', 1):>7} {num(r.get('first_s'), 's', 2):>7}"
              f" {num(r.get('prompt_tok_s'), ' tok/s'):>11} {num(r.get('tok_s'), ' tok/s'):>10}  {shown}")
    print("\nLOAD: cold start, – if it was already in memory. FIRST: wait for the first token."
          "\nREADS: prompt tokens per second. WRITES: tokens per second while answering.")


def _local(args) -> int:
    """List, find, add and remove local servers that speak the OpenAI API."""
    from . import config as config_mod
    from . import local

    cfg = config_mod.load()

    def apply() -> None:
        print(f"Saved to {config_mod.save(cfg)}")
        if _tell_daemon(cfg, "/config/local-servers", {"servers": cfg.local_servers}):
            print("Applied to the running daemon too.")

    if args.action == "add":
        name, url = (args.name or "").strip().lower(), local.clean_url(args.url or "")
        problem = local.check_entry(name, url)
        if problem:
            print(f"{problem}\nUse: llm-sidecar local add NAME URL   "
                  "e.g. llm-sidecar local add omlx http://127.0.0.1:8000", file=sys.stderr)
            return 1
        spec: dict = {"url": url}
        if args.api_key:
            spec["api_key"] = args.api_key
        if args.thinking:
            spec["thinking"] = True
        servers = dict(cfg.local_servers)
        servers[name] = spec if len(spec) > 1 else url
        cfg.local_servers = servers
        srv = local.server(cfg, name)
        rows = local.listing(srv)
        if rows is None:
            print(f"{name}: nothing answered at {url}/v1/models. Saved anyway; "
                  "its models appear once the server is running.")
        else:
            chat = [r for r in rows if r["kind"] == "chat"]
            print(f"{name}: {len(chat)} chat model(s) at {url}")
            for r in chat:
                print(f"  {local.model_id(srv, r['name'])}")
        if not srv.on_this_machine:
            print("  This address is not this machine: prompts sent to these models leave it.")
        apply()
        return 0

    if args.action == "remove":
        name = (args.name or "").strip().lower()
        if name not in cfg.local_servers:
            print(f"No local server named {name!r}.", file=sys.stderr)
            return 1
        servers = dict(cfg.local_servers)
        servers.pop(name)
        cfg.local_servers = servers
        pinned = [t for t, m in cfg.models.items() if m.startswith(f"local/{name}/")]
        if pinned:
            print(f"Tier(s) {', '.join(pinned)} are still locked to a model on {name}; "
                  "set them with: llm-sidecar config tier <tier> auto")
        apply()
        return 0

    if args.action == "unload":
        # What a server holds stays held until it is asked: oMLX keeps a
        # model for its idle time, EXO keeps an instance until it is deleted.
        held = local.loaded(cfg)
        if args.name and args.name not in held:
            print(f"{args.name} is not in memory. In memory now: {', '.join(held) or 'nothing'}",
                  file=sys.stderr)
            return 1
        done = [m for m in ([args.name] if args.name else held) if local.unload_one(cfg, m)]
        for m in done:
            print(f"unloaded {m}")
        left = [m for m in ([args.name] if args.name else held) if m not in done]
        for m in left:
            print(f"{m}: its server has no way to unload a model on request", file=sys.stderr)
        if not held:
            print("Nothing is in memory on a local server.")
        return 1 if left else 0

    if args.action == "detect":
        found = local.detect(cfg)
        if not found:
            print("No OpenAI-compatible server answered on the usual ports "
                  f"({', '.join(str(p) for _, p in local.WELL_KNOWN)}).\n"
                  "If yours listens elsewhere: llm-sidecar local add NAME URL")
            return 1
        for f in found:
            state = "already added" if f["configured"] else f"llm-sidecar local add {f['name']} {f['url']}"
            print(f"{f['url']}   {len(f['models'])} model(s)   {state}")
            for m in f["models"][:8]:
                print(f"  {m}")
        return 0

    # list
    servers = local.servers(cfg)
    if not servers:
        print("No local servers added. Ollama needs none; for oMLX, LM Studio, mlx-lm,\n"
              "llama.cpp and the like:\n\n"
              "  llm-sidecar local detect            # what is running on the usual ports\n"
              "  llm-sidecar local add NAME URL      # e.g. omlx http://127.0.0.1:8000")
        return 0
    for srv in servers:
        rows = local.listing(srv)
        where = "" if srv.on_this_machine else "   (not this machine)"
        print(f"{srv.name}   {srv.url}{where}   {'running' if rows is not None else 'not running'}")
        for r in rows or []:
            if r["kind"] == "other":
                continue
            size = f"{'~' if r['size_estimated'] else ' '}{r['size_bytes'] / 1024 ** 3:5.1f}G" if r["size_bytes"] else "      ?"
            tags = [t for t in ("embedding" if r["kind"] == "embedding" else "",
                                "loaded" if r["loaded"] else "") if t]
            print(f"  {local.model_id(srv, r['name']):<56} {size}  {' '.join(tags)}")
    return 0


def _mac(args) -> int:
    """A second Mac running oMLX: find it, add it, change it, see it."""
    import getpass

    from . import config as config_mod
    from . import local, macs

    cfg = config_mod.load()

    def apply(spec: dict) -> bool:
        before, cfg.second_mac = cfg.second_mac, spec
        if spec and macs.second(cfg) is None:
            cfg.second_mac = before
            print("Not saved: a port is 1 to 65535, and a name is lower-case letters, digits, - and _.",
                  file=sys.stderr)
            return False
        macs.forget()
        print(f"Saved to {config_mod.save(cfg, only=('second_mac',))}")
        if _tell_daemon(cfg, "/config/second-mac", {"second_mac": spec}):
            print("Applied to the running daemon too.")
        return True

    if args.action == "find":
        found = macs.find(args.port or macs.DEFAULT_PORT)
        for f in found:
            what = "oMLX is running" if f["omlx"] else "no oMLX answered"
            print(f"{f['name'] or f['address']}   {f['address']}   {what}")
            if f["omlx"]:
                print(f"  llm-sidecar mac add {f['name'] or f['address']}")
        if found:
            return 0
        cable = macs._mac_on_cable()
        print(f"A {cable} is plugged in, but nothing answered over the cable. Check that it is awake\n"
              "and that Thunderbolt Bridge is on in System Settings, Network, on both Macs."
              if cable else "No Mac found on a cable.", file=sys.stderr)
        print("By name instead: llm-sidecar mac add <its name>.local", file=sys.stderr)
        return 1

    current = dict(cfg.second_mac or {})
    if args.action == "add":
        host, port = macs.parse_host(args.host or "")
        if not host:
            print("Give the other Mac's name or address, e.g. llm-sidecar mac add other-mac.local\n"
                  "To look on the cable: llm-sidecar mac find", file=sys.stderr)
            return 1
        name = (args.name or macs.DEFAULT_NAME).strip().lower()
        if not local.NAME_RE.match(name) or name in cfg.local_servers:
            print(f"{name!r} cannot be used: lower-case letters, digits, - and _, and not the name "
                  "of a local server.", file=sys.stderr)
            return 1
        key = args.api_key
        if key is None and sys.stdin.isatty():
            key = getpass.getpass("API key of oMLX on that Mac (not shown): ").strip()
        # The copy here that the second Mac stands in for.
        pair = next((s.name for s in local.servers(cfg)
                     if s.on_this_machine and s.name.startswith("omlx")), "omlx")
        spec = {"name": name, "hosts": [host], "port": macs.DEFAULT_PORT if args.port is None and port is None else
                port if args.port is None else args.port,
                "use": args.use or "auto", "network": args.wifi == "on", "pairs_with": pair}
        if args.split:
            spec["split"] = args.split == "on"
        if args.local:
            spec["local"] = args.local == "on"
        if key:
            spec["api_key"] = key
        if local.server(cfg, pair) is None:
            print("oMLX on this Mac is not added yet, so nothing is shared until it is:\n"
                  "  llm-sidecar local add omlx http://127.0.0.1:8000")
        if not apply(spec):
            return 1
    elif args.action == "remove" and cfg.second_mac:
        # Before the check below, so that an entry that is no good can go too.
        apply({})
        return 0
    elif args.action == "choose":
        from . import choose, setup
        ui = setup.UI("yes" if args.yes else "ask" if sys.stdin.isatty() else "check")

        def save(c) -> None:
            config_mod.save(c, only=("chosen_models",))
            _tell_daemon(c, "/config/chosen-models", {"models": c.chosen_models})
        try:
            return choose.run(cfg, [n for n in (args.host, *args.more) if n], ui, save)
        except KeyboardInterrupt:
            print("\nStopped. A download on the other Mac carries on.", file=sys.stderr)
            return 130
    elif args.action == "split":
        from . import setup, split
        if not args.host:
            print("Which model? One that both Macs have: llm-sidecar mac", file=sys.stderr)
            return 1
        ui = setup.UI("yes" if args.yes else "ask" if sys.stdin.isatty() else "check")
        if args.off:
            return split.take_down(cfg, args.host, ui)
        return split.set_up(cfg, args.host, ui, args.ssh)
    elif not macs.second(cfg):
        print("No second Mac is set up. A second Mac running oMLX with the same model takes over\n"
              "when this one is full, busy or not running it:\n\n"
              "  llm-sidecar mac find                  # look on the cable\n"
              "  llm-sidecar mac add other-mac.local   # by name")
        return 0 if args.action == "status" else 1
    elif args.action == "set":
        if args.wifi:
            current["network"] = args.wifi == "on"
        if args.use:
            current["use"] = args.use
        if args.split:
            current["split"] = args.split == "on"
        if args.local:
            current["local"] = args.local == "on"
        if args.api_key:
            current["api_key"] = args.api_key
        if args.port is not None:
            current["port"] = args.port
        if current == cfg.second_mac:
            print("Nothing to change: give --use, --split, --wifi, --local, --api-key or --port.", file=sys.stderr)
            return 1
        if not apply(current):
            return 1

    s = macs.status(cfg)
    if s["wifi"] and args.action in ("add", "set"):
        print("Wi-Fi is allowed: prompts, replies and the API key then cross that network "
              "unencrypted. Use it on a network you trust.")
    print(f"\n{s['message']}")
    print(f"  use {s['use']} · {'cable, then Wi-Fi or Ethernet' if s['wifi'] else 'cable only'}"
          + (f" · {s['address']}" if s["address"] else "")
          + (" · counts as local" if s.get("local") else ""))
    for m in s["models"]:
        both = m["name"] in s["shared"]
        tags = ("on both Macs" if both else f"only there: local/{s['name']}/{m['name']}") \
            + (", loaded" if m["loaded"] else "")
        print(f"  {m['name']:<44} {m['size_bytes'] / 1024 ** 3:5.1f}G  {tags}")
    for name in s["split"]:
        print(f"  {name:<44} split across both, for when neither has room")
    if s["state"] == "ready" and not s["shared"]:
        print("  No model is on both Macs yet, so nothing moves by itself. Download the same one there.")
    return 0 if s["state"] in ("ready", "off") else 1


def _tell_daemon(cfg, path: str, body: dict) -> bool | None:
    """Apply a setting to a running daemon as well as the file, so a change
    made here does not wait for a restart. None if no daemon answered, False
    if one refused, which is said here."""
    import httpx
    from . import config as config_mod

    headers = {"X-Sidecar-Config": str(config_mod.CONFIG_FILE)}
    if cfg.daemon_token:
        headers["Authorization"] = f"Bearer {cfg.daemon_token}"
    try:
        r = httpx.post(f"http://127.0.0.1:{cfg.daemon_port}{path}", json=body,
                       headers=headers, timeout=3.0,
                       trust_env=False)     # a proxy would be handed the key in it
    except httpx.HTTPError:
        return None
    if r.status_code == 200:
        return True
    try:
        why = str(r.json().get("detail") or "")
    except (ValueError, AttributeError):
        why = ""
    print(f"! The running daemon did not take this (HTTP {r.status_code}{': ' + why if why else ''}). "
          "It goes on with what it had until it is restarted.", file=sys.stderr)
    return False


def _allowances(args) -> int:
    import json as _json
    from . import Sidecar

    r = Sidecar().allowances(refresh=args.refresh)
    if args.json:
        print(_json.dumps(r, indent=2, default=str))
        return 0
    mark = {"ok": "ok  ", "warn": "low ", "exhausted": "OUT ", "off": "off ", "unknown": "?   "}
    for e in r["providers"]:
        print(f"{mark.get(e.get('state'), '?   ')} {e['label']}")
        print(f"     {e.get('summary', '')}")
        if e.get("source") == "estimated":
            print("     (estimated: no API reports this balance)")
    return 0


def _usage(args) -> int:
    from . import ledger

    s = ledger.summary(args.days)
    if not s["calls"]:
        print("No usage recorded yet.")
        return 0
    window = f"last {args.days} days" if args.days else "all time"
    print(f"{window}: {s['calls']} calls · ${s['cost_usd']:.4f} · "
          f"{s['total_tokens']:,} tokens · {s['cached']} served from cache\n")
    print(f"{'MODEL':<40} {'CALLS':>6} {'COST':>10} {'TOKENS':>10} {'AVG':>7}")
    for m in s["by_model"]:
        print(f"{m['model'][:40]:<40} {m['calls']:>6} {m['cost_usd']:>10.4f} "
              f"{m['total_tokens']:>10,} {m['avg_latency_s']:>6.1f}s")
    if s.get("by_caller"):
        print(f"\n{'CALLS':>6}  WHO ASKED, AND FOR WHICH MODEL")
        for c in s["by_caller"][:15]:
            print(f"{c['calls']:>6}  {c['caller']}  →  {c['model']}")
    return 0


def _config(args) -> int:
    """Set the key without needing the daemon running, or curl."""
    from . import config as config_mod

    cfg = config_mod.load()

    if args.action == "key":
        key = (args.value or "").strip()
        if not key:
            print("Pass the key: llm-sidecar config key sk-or-…", file=sys.stderr)
            return 1
        cfg.openrouter_api_key = key
        if args.save:
            path = config_mod.save(cfg, include_api_key=True, only=("openrouter_api_key",))
            print(f"Saved to {path}")
            if _tell_daemon(cfg, "/config/api-key", {"key": key}):
                print("Applied to the running daemon too.")
            print("  Plain text, readable by anything running as you.")
        else:
            print("Key accepted but NOT saved — this process is about to exit, "
                  "so that achieved nothing.")
            print()
            print("  Persist it:   llm-sidecar config key <KEY> --save")
            print("  Or per-shell: export OPENROUTER_API_KEY=<KEY>")
            return 1
        return 0

    if args.action == "budget":
        if args.value not in ("free", "cheap", "best"):
            print("Budget must be free, cheap or best.", file=sys.stderr)
            return 1
        cfg.default_budget = args.value
        print(f"Saved to {config_mod.save(cfg, only=('default_budget',))}")
        if _tell_daemon(cfg, "/config/budget", {"budget": args.value}):
            print("Applied to the running daemon too.")
        return 0

    if args.action == "tier":
        tier, model = (args.value or "").strip(), (args.model or "").strip()
        if tier not in ("fast", "balanced", "powerful") or not model:
            print("Use: llm-sidecar config tier fast|balanced|powerful <model id|auto>\n"
                  "  e.g. llm-sidecar config tier powerful claude/opus", file=sys.stderr)
            return 1
        config_mod.pin(tier, "" if model == "auto" else model)
        print(f"{tier} → {model}. Saved to {config_mod.CONFIG_FILE}")
        if _tell_daemon(cfg, "/config/tier", {"tier": tier, "model": "" if model == "auto" else model}):
            print("Applied to the running daemon too.")
        return 0

    if args.action == "show":
        key = cfg.openrouter_api_key
        print(f"config file    : {config_mod.CONFIG_FILE}")
        print(f"openrouter key : {config_mod.mask_key(key) or 'not set'}")
        print(f"budget         : {cfg.default_budget}")
        print(f"ollama         : {cfg.ollama_host}")
        from . import local
        for srv in local.servers(cfg):
            print(f"local server   : {srv.name} · {srv.url}"
                  f"{' · key set' if srv.api_key else ''}")
        print(f"search         : {cfg.search_provider}")
        print(f"locked tiers   : {cfg.models or 'none'}")
        print(f"claude/ (CLI)  : {'on' if cfg.claude_cli_enabled else 'off'}")
        print(f"claude-api/    : {'on' if cfg.claude_api_enabled else 'off'} · "
              f"${cfg.claude_api_monthly_credit_usd:g}/period from day {cfg.claude_api_reset_day}")
        return 0

    if args.action in ("claude-api-credit", "claude-api-reset-day"):
        try:
            if args.action == "claude-api-credit":
                amount = float(args.value)
                if not math.isfinite(amount):
                    raise ValueError(args.value)
                cfg.claude_api_monthly_credit_usd = max(0.0, amount)
            else:
                cfg.claude_api_reset_day = min(31, max(1, int(args.value)))
        except ValueError:
            print("Give a number.", file=sys.stderr)
            return 1
        print(f"Saved to {config_mod.save(cfg)}")
        _tell_daemon(cfg, "/config/claude-api", {
            "monthly_credit_usd": cfg.claude_api_monthly_credit_usd,
            "reset_day": cfg.claude_api_reset_day})
        return 0

    if args.action == "claude-api":
        from . import claude_api

        want = (args.value or "").strip().lower()
        if want not in ("on", "off", ""):
            print("Use: llm-sidecar config claude-api on|off", file=sys.stderr)
            return 1
        if want:
            cfg.claude_api_enabled = (want == "on")
            print(f"Saved to {config_mod.save(cfg)}")
            _tell_daemon(cfg, "/config/claude-api", {"enabled": cfg.claude_api_enabled})
        info = claude_api.check(cfg)
        s = claude_api.spend(cfg)
        print(f"enabled        : {'yes' if info['enabled'] else 'no'}")
        print(f"sdk            : {'installed' if info['sdk'] else 'missing'}")
        print(f"credentials    : {info['credentials'] or 'none'}")
        print(f"allowance      : ${s['allowance_usd']:g} per period, renews {s['resets']}")
        print(f"spent          : ${s['spent_usd']:.4f} this period (sidecar's own count)")
        print(f"               : {info['detail']}")
        if info["enabled"] and info["credentials"]:
            print()
            print("Use it by naming a model:")
            print("  llm-sidecar ask --model claude-api/haiku \"...\"")
        return 0 if info["sdk"] and (not info["enabled"] or info["credentials"]) else 1

    if args.action == "images-yield":
        want = (args.value or "").strip().lower()
        if want not in ("on", "off", ""):
            print("Use: llm-sidecar config images-yield on|off", file=sys.stderr)
            return 1
        if want:
            cfg.images_yield = (want == "on")
            print(f"Saved to {config_mod.save(cfg, only=('images_yield',))}")
            _tell_daemon(cfg, "/config/images-yield", {"enabled": cfg.images_yield})
        print("An idle image model gives way when a local model needs the memory: "
              + ("on" if cfg.images_yield else "off"))
        return 0

    if args.action == "claude-cli":
        from . import claude_cli

        want = (args.value or "").strip().lower()
        if want not in ("on", "off", ""):
            print("Use: llm-sidecar config claude-cli on|off", file=sys.stderr)
            return 1

        if want:
            cfg.claude_cli_enabled = (want == "on")
            print(f"Saved to {config_mod.save(cfg)}")
            _tell_daemon(cfg, "/config/claude-cli", {"enabled": cfg.claude_cli_enabled})

        info = claude_cli.check(cfg)
        print(f"claude binary  : {info['binary'] or 'not found'}")
        print(f"version        : {info['version'] or 'unknown'}")
        print(f"enabled        : {'yes' if info['enabled'] else 'no'}")
        if info["authenticated"] is not None:
            print(f"signed in      : {'yes' if info['authenticated'] else 'no'}")
        print(f"               : {info['detail']}")
        if info["enabled"] and info["authenticated"]:
            print()
            print("Use it by naming a model:")
            print("  llm-sidecar ask --model claude/sonnet \"...\"")
            print("Or make it a tier default, in the dashboard or the environment:")
            print("  export LLM_SIDECAR_MODEL_POWERFUL=claude/opus")
        return 0 if (info["binary"] and (not info["enabled"] or info["authenticated"]))\
            else 1

    if args.action == "clear-key":
        cfg.openrouter_api_key = None
        # Explicit, because save() now preserves an on-disk key by default —
        # removing it has to be asked for, not implied.
        config_mod.save(cfg, clear_api_key=True, only=())
        print("Key removed from the config file.")
        told = _tell_daemon(cfg, "/config/api-key", {"key": ""})
        if told:
            print("Applied to the running daemon too.")
        print("  An OPENROUTER_API_KEY in your environment still wins over this.")
        return 1 if told is False else 0
    return 2


def _image(args) -> int:
    from . import images as im
    from .images import engine, profiles as pf

    if args.action == "profiles":
        print(f"{'PROFILE':<24} {'STEPS':>5} {'REFS':>4} {'PEAK':>6}  {'COMMERCIAL':<10} LICENCE")
        for p in pf.describe():
            print(f"{p['name']:<24} {p['steps']:>5} {p['max_refs']:>4} "
                  f"{p['peak_gib']:>5.0f}G  {'yes' if p['commercial_ok'] else 'NO':<10} {p['licence']}")
        print()
        print("Ask for a profile, not a model. Each one fixes the model, steps,")
        print("quantisation and licence together, so upgrading it upgrades every caller.")
        return 0

    if args.action == "status":
        s = engine.status()
        if not s["available"]:
            print("Image generation is not installed.")
            print('  pip install "llm-sidecar[images]"      (Apple Silicon only)')
            return 1
        print(f"mflux          : {s['mflux']}")
        print(f"resident model : {s['loaded'] or 'none'}")
        if s["loaded"]:
            print(f"idle           : {s['idle_s']:.0f}s "
                  f"(unloads after {engine.IDLE_UNLOAD_S // 60:.0f} min)")
        print(f"usable memory  : {s['usable_gib']} GiB")
        return 0

    if args.action == "bench":
        return _image_bench(args)

    if args.action == "prepare":
        print(f"Preparing {args.profile}: saving a quantised copy so it loads "
              f"without the full-precision peak.")
        print("This loads the model the slow way one last time. It needs the "
              "same free memory a normal cold load does, and waits for it.")
        try:
            r = im.prepare(args.profile, wait_for_memory_s=args.wait)
        except im.ImageError as e:
            print(str(e), file=sys.stderr)
            return 1
        if r.get("already"):
            print(f"already prepared: {r['path']}")
        else:
            print(f"saved {r.get('size_gib')} GiB to {r['path']}")
        if r.get("peak_gib"):
            print(f"peak memory    : {r['peak_gib']} GiB (was {r['was_peak_gib']} GiB)")
        return 0

    if not args.prompt and args.profile != "upscale":
        print("Give a prompt: llm-sidecar image gen \"a red apple\" --out ./pics",
              file=sys.stderr)
        return 1

    try:
        r = im.generate(im.ImageRequest(
            prompt=args.prompt, profile=args.profile, out_dir=args.out,
            stem=args.stem, refs=args.refs, negative=args.negative or None,
            width=args.width, height=args.height, steps=args.steps,
            seed=args.seed, resolution=args.resolution, project=args.project,
            commercial=not args.non_commercial,
        ))
    except im.ImageError as e:
        print(str(e), file=sys.stderr)
        return 1

    if r.skipped:
        print(f"up to date, skipped: {r.path}")
        return 0
    print(f"{r.path}")
    print(f"  {r.profile} · {r.model} · seed {r.seed} · {r.seconds:.1f}s"
          f"{'' if r.warm else '  (cold model — the next one is faster)'}")
    print(f"  manifest: {r.manifest_path}")
    return 0


def _image_bench(args) -> int:
    """Measure what keeping a model resident actually saves, on this machine.

    The whole argument for a shared service over `mflux` per subprocess is
    that reloading costs real time. That is a number, not an opinion, so it
    gets measured rather than asserted."""
    import tempfile

    from . import images as im
    from .images import engine

    try:
        engine.require()
    except im.ImageError as e:
        print(str(e), file=sys.stderr)
        return 1

    profile = args.profile
    prompt = args.prompt or "a red apple on a wooden table, soft daylight"
    runs = max(2, args.runs)

    # Four runs by default, not two, and every one is printed.
    #
    # A two-run bench said this machine was fine. The third run was the one
    # that fell off a cliff — 23.9s, 22.5s, then 77.6s — because MLX's buffer
    # cache had grown to 16 GiB by then and the kernel started paging. An
    # average would have hidden that; the slowest run is the number you
    # actually live with.
    print(f"  {profile} at {args.width or 1024}x{args.height or 1024}, "
          f"{runs} runs\n")
    # The bench runs in-process on purpose (see below), so while a daemon is
    # up there can be two models resident at once — which is the memory
    # pressure this bench exists to detect. Say so rather than let it look
    # like a property of the profile.
    from . import config as config_mod
    if im.daemon_available(config_mod.load()):
        print("  note: the daemon is running and may hold a model resident.")
        print("  These runs load their own, so figures include that. Stop")
        print("  the service for a clean measurement.\n")
    with tempfile.TemporaryDirectory() as tmp:
        engine.RESIDENT.unload()
        times = []
        for i in range(runs):
            # allow_daemon=False because this command measures THIS
            # process's engine: it unloads the resident model above and
            # reads mlx_cache_gib from engine.status() below. Delegating
            # would do the work in the daemon and report the cache of a
            # process that never loaded anything — four runs of 0G.
            r = im.generate(im.ImageRequest(
                prompt=f"{prompt} (take {i})", profile=profile, out_dir=tmp,
                stem=f"bench{i}", width=args.width or 1024,
                height=args.height or 1024, seed=100 + i, project="bench",
            ), allow_daemon=False)
            times.append(r.seconds)
            st = engine.status()
            print(f"  run{i + 1} {r.seconds:6.1f}s  "
                  f"{'cold' if i == 0 else 'warm'}  "
                  f"mlx cache {st.get('mlx_cache_gib', '?')}G")

    steady = times[1:] or times
    best, worst = min(steady), max(steady)
    print()
    print(f"  first {times[0]:.1f}s · then {best:.1f}-{worst:.1f}s")
    if worst > best * 1.5:
        print()
        print("  Unstable: the slowest steady run is more than half again the")
        print("  fastest. That is memory pressure, not the model. Close "
              "something,")
        print("  or use a profile with a smaller peak.")
    return 0


def _service(args) -> int:
    from . import service
    from .types import SidecarError

    try:
        if args.action == "install":
            r = service.install(port=args.port)
            print(f"Installed as a {r['manager']} service on port {r['port']}.")
            print(f"  definition : {r['path']}")
            if r.get("log"):
                print(f"  logs       : {r['log']}")
            if r.get("note"):
                print(f"  note       : {r['note']}")
            print()
            print("It starts at login and restarts if it dies.")
            print(f"  check: curl -s localhost:{r['port']}/health")
        elif args.action == "uninstall":
            r = service.uninstall()
            print("Removed." if r["removed"] else "Nothing was installed.")
        else:
            s = service.status()
            print(f"platform  : {s['platform']}")
            print(f"installed : {'yes' if s['installed'] else 'no'}  ({s['path']})")
            print(f"running   : {'yes' if s['running'] else 'no'}")
            print(f"logs      : {s['log']}")
            if not s["installed"]:
                print()
                print("  Install it: llm-sidecar service install")
    except SidecarError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _searxng(args) -> int:
    from . import config as config_mod
    from . import searxng_native as native
    from .search import health
    from .types import SidecarError

    cfg = config_mod.load()
    try:
        if args.action == "install":
            r = native.install(cfg, port=args.port or native.DEFAULT_PORT)
            print(f"\nReady at {r['url']}  (SearXNG {r['commit']}, {r['commit_date'][:10]})")
            print(f"Runs at login, restarts if it dies. Files: {r['home']}")
            if r["hint"]:
                print("\n" + r["hint"])
        elif args.action == "update":
            r = native.update()
            if r["updated"]:
                print(f"Updated {r['from']} → {r['commit']} ({r['commit_date'][:10]}).")
            else:
                print(f"Already current: {r['commit']} ({r['commit_date'][:10]}).")
        elif args.action == "uninstall":
            native.uninstall(purge=args.purge)
            print("Removed the SearXNG service." + (" Deleted its files." if args.purge
                  else f" Files kept in {native.home()} (--purge deletes them)."))
        elif args.action == "logs":
            lines = native.log_path().read_text(encoding="utf-8", errors="replace").splitlines()
            print("\n".join(lines[-args.lines:]) or "(no output)")
        else:
            s = native.status(cfg, with_engines=True)
            h = health(cfg)
            print(f"search         : {h['state']} — {h['message']}")
            if not s["installed"]:
                print("SearXNG        : not installed (`llm-sidecar searxng install`)")
                return 0
            print(f"SearXNG        : {'answering' if s['answering'] else 'NOT answering'}"
                  f" at {s['url']} (service {'running' if s['service_running'] else 'stopped'})")
            age = f", {s['age_days']} days old" if s["age_days"] is not None else ""
            print(f"version        : {s['commit']}{age}"
                  + ("  — run `llm-sidecar searxng update`" if s["stale"] else ""))
            eng = s.get("engines")
            if eng:
                failing = ", ".join(f"{e['engine']} ({e['reason']})" for e in eng["failing"])
                print(f"test query     : {eng['results']} results"
                      + (f"; failing: {failing}" if failing else "; all engines answered"))
            print(f"log            : {s['log']}")
    except (SidecarError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _summarise(args) -> int:
    from . import Sidecar

    try:
        text = (sys.stdin.read() if args.file == "-"
                else open(args.file, encoding="utf-8").read())
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except UnicodeDecodeError:
        print(f"error: {args.file} is not UTF-8 text", file=sys.stderr)
        return 1
    try:
        print(Sidecar().summarise(text, style=args.style, focus=args.focus))
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _ask(args) -> int:
    from . import Sidecar

    sc = Sidecar()
    try:
        c = sc.complete(args.prompt, tier=args.tier, budget=args.budget,
                        model=args.model or None, max_tokens=args.max_tokens)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(c.text)
    if not args.quiet:
        cost = "free" if c.usage.cost_usd == 0 else f"${c.usage.cost_usd:.6f}"
        if c.model.startswith("claude/") and c.usage.cost_usd == 0:
            cost = "subscription"
        print(f"\n— {c.model} · {c.usage.total_tokens} tokens · {cost}", file=sys.stderr)
    return 0


def _answer(args) -> int:
    from . import Sidecar

    try:
        a = Sidecar().answer(" ".join(args.question),
                             max_sources=args.sources, via=args.via)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(a.__dict__, indent=2))
        return 0 if a.grounded else 1

    if not a.grounded:
        print("Not answered from the sources.\n", file=sys.stderr)
    print(a.text)
    if a.caveat:
        print(f"\nCaveat: {a.caveat}")
    if a.sources:
        print("\nSources:")
        for s in a.sources:
            print(f"  · {s}")
    # Non-zero when ungrounded, so a script can tell "I don't know" from an
    # answer without parsing prose.
    return 0 if a.grounded else 1


def _verify(args) -> int:
    from . import Sidecar

    sc = Sidecar()
    try:
        results = sc.verify(args.claims)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps([r.__dict__ for r in results], indent=2))
        return 1 if any(r.verdict == "contradicted" for r in results) else 0

    marks = {"supported": "✓", "contradicted": "✗", "unverified": "?", "not_a_claim": "—"}
    for r in results:
        print(f"{marks.get(r.verdict, '?')} [{r.verdict}] {r.claim}")
        if r.note:
            print(f"    {r.note}")
        for s in r.sources[:3]:
            print(f"    · {s}")
        print()
    # Non-zero when something was actually contradicted, so this is usable in
    # a pipeline or a pre-commit hook.
    return 1 if any(r.verdict == "contradicted" for r in results) else 0


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="llm-sidecar", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    srv = sub.add_parser("serve", help="run the OpenAI-compatible HTTP daemon")
    srv.add_argument("--no-ui", action="store_true",
                     help="serve the API only, without the dashboard")
    srv.add_argument("--port", type=int, default=None)
    sub.add_parser("mcp", help="run the MCP server on stdio")
    sub.add_parser("status", help="show what is configured and reachable")
    su = sub.add_parser("setup", help="guided first run: finds what you have and asks about the rest")
    su.add_argument("-y", "--yes", action="store_true",
                    help="take every default without asking (downloads and installs included)")
    su.add_argument("--check", action="store_true", help="report only; same as `doctor`")
    sub.add_parser("doctor", help="check the install and say how to fix what is missing")

    mods = sub.add_parser("models", help="local models scored against this machine's memory")
    mods.add_argument("--context", type=int, default=8000, help="context length to budget for")
    mods.add_argument("--suggest", action="store_true",
                      help="what to pull, based on your memory, rather than what you have")

    pl = sub.add_parser("pull", help="download a model with the runtime that will run it")
    pl.add_argument("model", nargs="?",
                    help="an Ollama tag (qwen3.6:35b) or a Hugging Face repo "
                         "(mlx-community/Qwen3.6-35B-A3B-4bit, or org/name-GGUF:Q4_K_M). "
                         "Omit for suggestions that fit this machine")
    pl.add_argument("-y", "--yes", action="store_true", help="download without asking")
    pl.add_argument("--force", action="store_true",
                    help="download even if it will not fit in memory or on the disk")

    bn = sub.add_parser("bench", help="measure your local models: load time, speed, and what they can do")
    bn.add_argument("models", nargs="*",
                    help="model ids as `llm-sidecar models` lists them (default: every local "
                         "model that fits)")
    bn.add_argument("--all", action="store_true", help="include models that may not fit in memory")
    bn.add_argument("--quick", action="store_true", help="load time and writing speed only")
    bn.add_argument("--show", action="store_true", help="print the saved results without running")
    bn.add_argument("--json", action="store_true")

    use = sub.add_parser("usage", help="what you have spent, by model")
    use.add_argument("--days", type=int, default=30, help="0 for all time")

    co = sub.add_parser("code", help="a coding agent (Qwen Code) on a local model; nothing leaves the Mac")
    co.add_argument("--model", default=None,
                    help="Ollama model, or local/<server>/<model> (default: config code_model)")
    co.add_argument("--alt", action="store_true",
                    help="use the second coding model (config code_alt_model, else the model `local` stands for)")
    co.add_argument("--context", type=int, default=None, help="context length in tokens (default: config code_context, or code_alt_context with --alt)")
    co.add_argument("--check", action="store_true", help="set everything up and report, without starting")
    co.add_argument("--no-thinking", action="store_true", dest="no_thinking",
                    help="ask the model to answer without thinking first (faster; config code_thinking)")
    co.add_argument("agent_args", nargs=argparse.REMAINDER,
                    help="passed to qwen, after --  (e.g. -- --continue)")

    lo = sub.add_parser("local",
                        help="local servers that speak the OpenAI API (oMLX, LM Studio, mlx-lm…)")
    lo.add_argument("action", nargs="?", default="list",
                    choices=["list", "detect", "add", "remove", "unload"])
    lo.add_argument("name", nargs="?", default=None,
                    help="a short name, e.g. omlx; for unload, a model id (default: all)")
    lo.add_argument("url", nargs="?", default=None, help="e.g. http://127.0.0.1:8000")
    lo.add_argument("--api-key", default=None, dest="api_key",
                    help="if the server wants one (saved in the config file, owner-only)")
    lo.add_argument("--thinking", action="store_true",
                    help="let the sidecar's own calls to this server think (off by default)")

    mc = sub.add_parser("mac", help="a second Mac running oMLX, used when this one is full or busy")
    mc.add_argument("action", nargs="?", default="status",
                    choices=["status", "find", "add", "set", "remove", "choose", "split"])
    mc.add_argument("host", nargs="?", default=None,
                    help="for add: the other Mac's name or address, e.g. other-mac.local; "
                         "for choose and split: a model")
    mc.add_argument("more", nargs="*", help="for choose: more models")
    mc.add_argument("--yes", action="store_true", help="for choose and split: do it without asking")
    mc.add_argument("--off", action="store_true", help="for split: undo it")
    mc.add_argument("--ssh", default=None, metavar="USER@HOST",
                    help="for split: the login oMLX uses on the other Mac (default: its name)")
    mc.add_argument("--split", choices=["on", "off"], default=None,
                    help="for set: use models set up with `mac split` by itself (default on)")
    mc.add_argument("--name", default=None, help="what to call it in model ids (default mac2)")
    mc.add_argument("--api-key", default=None, dest="api_key",
                    help="its oMLX key; asked for when left out (saved in the config file, owner-only)")
    mc.add_argument("--port", type=int, default=None, help="its oMLX port (default 8000)")
    mc.add_argument("--use", choices=["auto", "manual", "off"], default=None,
                    help="auto: when it helps; manual: only for local/<name>/<model>; off")
    mc.add_argument("--wifi", choices=["on", "off"], default=None,
                    help="also use it over Wi-Fi or Ethernet when there is no cable (default off)")
    mc.add_argument("--local", choices=["on", "off"], default=None,
                    help="count it as part of the local setup: local_only requests and the names "
                         "local, local-alt and local-code may use it, over the cable only (default off)")

    al = sub.add_parser("allowances",
                        help="what each provider has left: credit, free requests, usage windows")
    al.add_argument("--refresh", action="store_true",
                    help="re-read now (spends one tiny claude/ call for the subscription windows)")
    al.add_argument("--json", action="store_true")

    sm = sub.add_parser("sum", help="summarise a file (- for stdin)")
    sm.add_argument("file")
    sm.add_argument("--style", default="brief", choices=["brief", "bullets", "detailed", "tldr"])
    sm.add_argument("--focus", default="")

    ca = sub.add_parser("cache", help="inspect or clear the response cache")
    ca.add_argument("action", nargs="?", default="stats", choices=["stats", "clear"])

    cf = sub.add_parser("config", help="set your API key, budget, and see what's configured")
    cf.add_argument("action",
                    choices=["key", "budget", "tier", "show", "clear-key", "claude-cli",
                             "claude-api", "claude-api-credit", "claude-api-reset-day",
                             "images-yield"])
    cf.add_argument("value", nargs="?", default="")
    cf.add_argument("model", nargs="?", default="",
                    help="for `config tier`: a model id, or auto to pick by budget")
    cf.add_argument("--save", action="store_true",
                    help="write it to the config file (plain text) rather than this process only")

    img = sub.add_parser("image", help="generate images locally (Apple Silicon)")
    img.add_argument("action", nargs="?", default="status",
                     choices=["gen", "profiles", "status", "bench", "prepare"])
    img.add_argument("prompt", nargs="?", default="")
    img.add_argument("--profile", default="standard")
    img.add_argument("--out", default=".", help="output directory")
    img.add_argument("--stem", default="image", help="filename stem")
    img.add_argument("--ref", action="append", dest="refs", default=[],
                     help="reference image (repeatable, for consistency profiles)")
    img.add_argument("--negative", default="")
    img.add_argument("--width", type=int)
    img.add_argument("--height", type=int)
    img.add_argument("--steps", type=int)
    img.add_argument("--seed", type=int)
    img.add_argument("--resolution", type=int,
                     help="upscale: target SHORT edge in pixels "
                          "(mflux scales by resolution / min(w, h))")
    img.add_argument("--project", default="", help="recorded in the manifest")
    img.add_argument("--runs", type=int, default=4,
                     help="with bench: how many images to time (default 4)")
    img.add_argument("--wait", type=float, default=600,
                     help="with prepare: seconds to wait for free memory (default 600)")
    img.add_argument("--non-commercial", action="store_true",
                     help="permit non-commercial profiles (cinematic, kontext-edit)")

    sv = sub.add_parser("service", help="run the daemon at login (launchd / systemd)")
    sv.add_argument("action", nargs="?", default="status",
                    choices=["install", "uninstall", "status"])
    sv.add_argument("--port", type=int, default=4001)

    ph = sub.add_parser(
        "phone", help="use it from your phone, privately, over Tailscale",
        description="Put the sidecar on your Tailscale network so your phone can use it "
                    "at home or away. Only your own signed-in devices can reach it; it is "
                    "not exposed to your Wi-Fi or the internet. Then open the printed "
                    "address on the phone, or use the Android app in mobile/.")
    ph.add_argument("action", nargs="?", default="on", choices=["on", "off", "status"])
    ph.add_argument("--port", type=int, default=None,
                    help="HTTPS port on your tailnet name (default 10000 + the local "
                         "port, so 14001). A port serving something else is refused")

    sx = sub.add_parser("searxng", help="run a local SearXNG for better search")
    sx.add_argument("action", nargs="?", default="status",
                    choices=["install", "update", "uninstall", "status", "logs"])
    sx.add_argument("--port", type=int, default=None, help="host port (default 8888)")
    sx.add_argument("--purge", action="store_true",
                    help="with uninstall: also delete the checkout and its environment")
    sx.add_argument("--lines", type=int, default=50, help="with logs: how many lines")

    ask = sub.add_parser("ask", help="one-shot completion")
    ask.add_argument("prompt")
    ask.add_argument("--tier", default=None, choices=["fast", "balanced", "powerful"])
    ask.add_argument("--budget", default=None, choices=["free", "cheap", "best"])
    ask.add_argument("--model", default=None,
                     help="a model id, e.g. claude-api/haiku, ollama/llama3.2:3b "
                          "or local/omlx/<model>")
    ask.add_argument("--max-tokens", type=_positive, default=1000, dest="max_tokens")
    ask.add_argument("-q", "--quiet", action="store_true", help="suppress the cost receipt")

    ans = sub.add_parser("answer", help="answer a question from live sources, with citations")
    ans.add_argument("question", nargs="+")
    ans.add_argument("--sources", type=int, default=4)
    ans.add_argument("--via", default="local", choices=["local", "openrouter"],
                     help="openrouter retrieves on their side — better sources, but billed")
    ans.add_argument("--json", action="store_true")

    ver = sub.add_parser("verify", help="fact-check claims against live web evidence")
    ver.add_argument("claims", nargs="+")
    ver.add_argument("--json", action="store_true")

    args = p.parse_args(argv)

    if args.cmd == "serve":
        from .daemon import main as serve
        serve(no_ui=args.no_ui, port=args.port)
        return 0
    if args.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
        return 0
    if args.cmd == "status":
        return _status()
    if args.cmd in ("setup", "doctor"):
        from . import setup
        check = args.cmd == "doctor" or args.check
        return setup.run("check" if check else "yes" if args.yes else "ask")
    if args.cmd == "models":
        return _models(args)
    if args.cmd == "bench":
        return _bench(args)
    if args.cmd == "pull":
        return _pull(args)
    if args.cmd == "usage":
        args.days = args.days or None
        return _usage(args)
    if args.cmd == "allowances":
        return _allowances(args)
    if args.cmd == "local":
        return _local(args)
    if args.cmd == "mac":
        return _mac(args)
    if args.cmd == "code":
        from . import code, config as config_mod
        extra = [a for a in args.agent_args if a != "--"] if args.agent_args else []
        cfg = config_mod.load()
        if args.no_thinking:
            cfg.code_thinking = False
        return code.run(cfg, model=args.model, context=args.context,
                        args=extra, check=args.check, alt=args.alt)
    if args.cmd == "sum":
        return _summarise(args)
    if args.cmd == "image":
        return _image(args)
    if args.cmd == "config":
        return _config(args)
    if args.cmd == "service":
        return _service(args)
    if args.cmd == "phone":
        from . import config as config_mod
        from . import phone
        return phone.run(args.action, config_mod.load(), https_port=args.port)
    if args.cmd == "searxng":
        return _searxng(args)
    if args.cmd == "cache":
        from . import cache
        if args.action == "clear":
            print(f"Removed {cache.clear()} cached entries.")
        else:
            s = cache.stats()
            print(f"{s['completions']} completions, {s['searches']} searches, "
                  f"{s['bytes'] / 1024:.0f} KiB at {s['path']}")
        return 0
    if args.cmd == "ask":
        return _ask(args)
    if args.cmd == "answer":
        return _answer(args)
    if args.cmd == "verify":
        return _verify(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
