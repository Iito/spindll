#!/usr/bin/env bash
# bench/run.sh — orchestrate inference benchmarks with automated engine lifecycle.
#
# Delegates all timing to the Rust bench binary (src/bin/bench.rs).
# This script handles server start/stop, health checks, cooldown, and markdown
# report generation.
#
# Modes:
#   compare        mlx-engine (lm-studio) vs spindll HTTP + gRPC  [default]
#   spindll        spindll HTTP + gRPC only
#   before-after   compare two spindll builds side by side, in pairs (merge gate)
#
# Examples:
#   bench/run.sh --model mlx-community/Llama-3.2-3B-Instruct-4bit
#   bench/run.sh --model ... --mode spindll
#
# Prerequisites:
#   cargo build --release --bin bench --bin bench-pairs --features cli
#   cargo build --release --bin spindll --features cli,http  (+ mlx on Apple Silicon)
#   brew install jq

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BENCH_BIN="$ROOT/target/release/bench"
PAIRS_BIN="$ROOT/target/release/bench-pairs"
RESULTS_DIR="$SCRIPT_DIR/results"

# ── Defaults ──────────────────────────────────────────────────────────────────

MODEL=""
RUNS=10
WARMUP=3
MAX_TOKENS=200
TEMPERATURE=0.0
TOP_P=0.95
TOP_K=40
SEED=42
COOLDOWN=5
MODE=compare

URL_MLX="http://localhost:1234"
URL_SPIN="http://localhost:8080"
GRPC_HOST=localhost
GRPC_PORT=50051
HTTP_PORT=8080
SPIN_PORT=50051

SPINDLL_BIN="$ROOT/target/release/spindll"

# before-after mode
BASE_REF=""
HEAD_REF=""
BASE_BIN=""
HEAD_BIN=""
PROTOCOL=http           # http or grpc (before-after only)
PAIRS=20                # base/head request pairs after the warm-ups
REGRESSION_THRESHOLD=5  # % decode tok/s drop that fails the gate

OUTPUT=""
PROMPTS=""
URL_SPIN_EXPLICIT=false
GRPC_PORT_EXPLICIT=false

# ── State ─────────────────────────────────────────────────────────────────────

SPINDLL_PID=""
LMS_MANAGED=false
WORK=""
SPINDLL_MANAGED=true
PAIR_PIDS=""            # the base and head servers of before-after mode
PAIR_PID=""
PAIR_HTTP=""
PAIR_GRPC=""

# ── Helpers ───────────────────────────────────────────────────────────────────

die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
info() { printf '  %s\n' "$*"; }
sep()  { printf '  %s\n' "$(printf '─%.0s' {1..58})"; }

slug() { printf '%s' "${1##*/}" | tr -c 'a-zA-Z0-9._-' '-'; }

cleanup() {
    if [[ -n "$SPINDLL_PID" ]]; then
        kill "$SPINDLL_PID" 2>/dev/null
        wait "$SPINDLL_PID" 2>/dev/null || true
    fi
    stop_pair_servers
    if $LMS_MANAGED; then
        lms server stop 2>/dev/null || true
    fi
    if [[ -n "$WORK" ]]; then
        rm -rf "$WORK"
    fi
}
trap cleanup EXIT INT TERM

# ── Health check ──────────────────────────────────────────────────────────────

wait_http() {
    local url="$1" label="$2" timeout="${3:-30}"
    printf '  waiting for %s ' "$label"
    for ((i = 0; i < timeout; i++)); do
        if curl -so /dev/null --max-time 2 "${url}/v1/models" 2>/dev/null; then
            printf ' ready (%ds)\n' "$i"
            return 0
        fi
        printf '.'
        sleep 1
    done
    printf ' timeout\n' >&2
    return 1
}

cooldown() {
    ((COOLDOWN > 0)) && { info "cooldown ${COOLDOWN}s ..."; sleep "$COOLDOWN"; }
}

port_in_use() {
    local host="$1" port="$2"
    command -v lsof >/dev/null || return 1
    lsof -nP -iTCP@"$host":"$port" -sTCP:LISTEN >/dev/null 2>&1
}

is_local_host() {
    [[ "$1" == "localhost" || "$1" == "127.0.0.1" || "$1" == "::1" ]]
}

next_free_local_port() {
    local port="$1"
    while port_in_use localhost "$port"; do
        port=$((port + 1))
    done
    printf '%s\n' "$port"
}

prepare_spindll_launch() {
    SPINDLL_MANAGED=true

    local explicit_ports=false
    if $URL_SPIN_EXPLICIT || $GRPC_PORT_EXPLICIT || [[ "$HTTP_PORT" != "8080" ]] || [[ "$SPIN_PORT" != "50051" ]]; then
        explicit_ports=true
    fi

    local http_busy=false
    local grpc_busy=false
    if is_local_host localhost; then
        port_in_use localhost "$HTTP_PORT" && http_busy=true
    fi
    if is_local_host "$GRPC_HOST"; then
        port_in_use "$GRPC_HOST" "$SPIN_PORT" && grpc_busy=true
    fi

    if ! $http_busy && ! $grpc_busy; then
        return
    fi

    if $explicit_ports; then
        if wait_http "$URL_SPIN" "existing spindll" 2 >/dev/null 2>&1; then
            info "warning: another process is already serving on $URL_SPIN / ${GRPC_HOST}:${SPIN_PORT}; reusing that instance because you explicitly selected these ports"
            info "warning: bench/run.sh will not start or stop a new spindll process for this phase"
            SPINDLL_MANAGED=false
            return
        fi
        die "ports already in use ($URL_SPIN / ${GRPC_HOST}:${SPIN_PORT}) and the existing process does not look like spindll"
    fi

    local new_http_port new_grpc_port
    new_http_port="$(next_free_local_port "$HTTP_PORT")"
    new_grpc_port="$(next_free_local_port "$SPIN_PORT")"
    while [[ "$new_http_port" == "$new_grpc_port" ]] || port_in_use localhost "$new_http_port" || port_in_use localhost "$new_grpc_port"; do
        [[ "$new_http_port" == "$new_grpc_port" ]] && new_grpc_port="$(next_free_local_port "$((new_grpc_port + 1))")"
        port_in_use localhost "$new_http_port" && new_http_port="$(next_free_local_port "$((new_http_port + 1))")"
        port_in_use localhost "$new_grpc_port" && new_grpc_port="$(next_free_local_port "$((new_grpc_port + 1))")"
    done

    info "warning: another process is already listening on the default spindll ports 8080/50051"
    info "warning: starting benchmark spindll on alternate ports ${new_http_port}/${new_grpc_port} instead"
    info "warning: running multiple spindll processes is your responsibility; it can exhaust memory and crash the machine or one of the servers"

    HTTP_PORT="$new_http_port"
    SPIN_PORT="$new_grpc_port"
    URL_SPIN="http://localhost:${HTTP_PORT}"
    GRPC_PORT="$SPIN_PORT"
}

# ── Engine lifecycle ──────────────────────────────────────────────────────────

# Convert spindll model name to the lms identifier lms load expects.
# e.g. mlx-community/Llama-3.2-1B-Instruct-4bit -> llama-3.2-1b-instruct
lms_model_name() {
    local basename="${MODEL##*/}"           # drop org prefix
    local stripped="${basename%-[0-9]*bit}" # drop -4bit / -8bit / etc.
    echo "$stripped" | tr '[:upper:]' '[:lower:]'
}

# Symlink the model from spindll's store into ~/.lmstudio/models/ so lms can
# see it without a separate download.
# If the symlink is newly created, stop any running server so it rescans
# the models directory on the next start.
ensure_lmstudio_symlink() {
    local org="${MODEL%%/*}"   # e.g. mlx-community
    local name="${MODEL##*/}"  # e.g. Llama-3.2-1B-Instruct-4bit
    local src="$HOME/.spindll/models/$org/$name"
    local dst_dir="$HOME/.lmstudio/models/$org"
    local dst="$dst_dir/$name"

    [[ -d "$src" ]] || die "model not in spindll store: $src  (run: spindll pull $MODEL)"

    if [[ -L "$dst" ]] || [[ -d "$dst" ]]; then
        return
    fi

    mkdir -p "$dst_dir"
    ln -s "$src" "$dst"
    info "symlinked $dst -> $src"
    info "stopping lm-studio so it rescans models on next start ..."
    lms server stop 2>/dev/null || true
    sleep 2
}

start_mlx() {
    command -v lms >/dev/null || die "lms CLI not found (install LM Studio)"
    ensure_lmstudio_symlink
    info "starting lm-studio server"
    lms server start 2>/dev/null || true
    LMS_MANAGED=true
    wait_http "$URL_MLX" "lm-studio" 30
    local lms_name
    lms_name="$(lms_model_name)"
    info "loading model: $lms_name"
    local i
    for ((i = 1; i <= 5; i++)); do
        if lms load "$lms_name" 2>/dev/null; then
            break
        fi
        ((i < 5)) || die "lms load '$lms_name' failed after 5 attempts"
        info "  lms load failed, retrying in 3s ($i/5) ..."
        sleep 3
    done
    sleep 2
}

stop_mlx() {
    local lms_name
    lms_name="$(lms_model_name)"
    info "unloading model: $lms_name"
    lms unload "$lms_name" 2>/dev/null || true
    info "stopping lm-studio"
    lms server stop 2>/dev/null || true
    LMS_MANAGED=false
}

start_spindll() {
    local bin="${1:-$SPINDLL_BIN}"
    [[ -x "$bin" ]] || die "spindll not found: $bin"
    prepare_spindll_launch
    if ! $SPINDLL_MANAGED; then
        SPINDLL_PID=""
        return
    fi
    info "starting: $bin serve --port $SPIN_PORT --http-port $HTTP_PORT"
    "$bin" serve --port "$SPIN_PORT" --http-port "$HTTP_PORT" \
        >"$WORK/spindll.log" 2>&1 &
    SPINDLL_PID=$!
    wait_http "$URL_SPIN" "spindll" 60
}

stop_spindll() {
    if ! $SPINDLL_MANAGED; then
        info "leaving user-managed spindll running on $URL_SPIN / ${GRPC_HOST}:${SPIN_PORT}"
        return
    fi
    if [[ -n "$SPINDLL_PID" ]]; then
        info "stopping spindll (pid $SPINDLL_PID)"
        kill "$SPINDLL_PID" 2>/dev/null || true
        wait "$SPINDLL_PID" 2>/dev/null || true
        SPINDLL_PID=""
        sleep 1
    fi
}

# ── Feature detection ─────────────────────────────────────────────────────────

build_features() {
    local feats="cli,http"
    if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
        feats="$feats,mlx"
    fi
    printf '%s' "$feats"
}

# ── Bench runner ──────────────────────────────────────────────────────────────

ensure_bench() {
    if [[ ! -x "$BENCH_BIN" || ! -x "$PAIRS_BIN" ]]; then
        info "building bench binaries ..."
        (cd "$ROOT" && cargo build --release --bin bench --bin bench-pairs --features cli)
    fi
}

ensure_spindll() {
    if [[ ! -x "$SPINDLL_BIN" ]]; then
        local feats
        feats="$(build_features)"
        info "building spindll binary (features: $feats) ..."
        (cd "$ROOT" && cargo build --release --bin spindll --features "$feats")
    fi
}

run_bench() {
    local phase="$1"
    local cmd=(
        "$BENCH_BIN"
        --phase "$phase"
        --model "$MODEL"
        --runs  "$RUNS"
        --warmup "$WARMUP"
        --max-tokens "$MAX_TOKENS"
        --temperature "$TEMPERATURE"
        --top-p "$TOP_P"
        --top-k "$TOP_K"
        --seed  "$SEED"
        --url-mlx  "$URL_MLX"
        --url-spin "$URL_SPIN"
        --grpc-host "$GRPC_HOST"
        --grpc-port "$GRPC_PORT"
        --json
    )
    [[ -n "$PROMPTS" ]] && cmd+=(--prompts "$PROMPTS")
    "${cmd[@]}"
}

# ── Markdown report ───────────────────────────────────────────────────────────

prompt_description() {
    if [[ -n "$PROMPTS" ]]; then
        IFS=',' read -ra ps <<< "$PROMPTS"
        if ((${#ps[@]} == 1)); then
            printf '**Prompt:** %s  ' "${ps[0]}"
        else
            printf '**Prompts (%d, cycling):**' "${#ps[@]}"
            local first=true
            for p in "${ps[@]}"; do
                $first || printf ' &nbsp;·&nbsp;'
                printf ' _%s_' "$p"
                first=false
            done
            printf '  '
        fi
    else
        printf '**Prompts (4, cycling):** _Explain how transformers work in simple terms._ &nbsp;·&nbsp; _What are the key differences between Python and Rust?_ &nbsp;·&nbsp; _Write a haiku about machine learning._ &nbsp;·&nbsp; _Describe the process of photosynthesis._  '
    fi
}

generate_report() {
    local json="$1" output="$2" title="$3" pairs_json="$4" extra="${5:-}"

    mkdir -p "$(dirname "$output")"

    local prompt_desc
    prompt_desc="$(prompt_description)"

    jq -r \
        --arg title "$title" \
        --arg date "$(date '+%Y-%m-%d %H:%M')" \
        --arg model "$MODEL" \
        --arg prompt_desc "$prompt_desc" \
        --arg runs "$RUNS" \
        --arg warmup "$WARMUP" \
        --arg max_tokens "$MAX_TOKENS" \
        --arg temp "$TEMPERATURE" \
        --arg seed "$SEED" \
        --arg extra "$extra" \
        --argjson pairs "$pairs_json" \
    '
    # ── helpers ──
    def stats:
      sort | . as $v | length as $n |
      if $n == 0 then {mean:0, median:0, min:0, max:0}
      else {
        mean:   ($v | add / $n),
        median: (if $n % 2 == 1 then $v[$n/2|floor]
                 else ($v[$n/2-1] + $v[$n/2]) / 2 end),
        min: $v[0],
        max: $v[$n-1]
      } end;
    def fmt($d):
      . * pow(10;$d) | round / pow(10;$d) | tostring;
    def pct:
      if .[1] == 0 then "n/a"
      else ((.[0] - .[1]) / .[1] * 100) |
           (if . >= 0 then "+" else "" end) + fmt(1) + "%"
      end;
    def md_row:  "| " + join(" | ") + " |";
    def md_sep:  [range(length) | "---"] | md_row;

    # ── compute stats per engine ──
    .engines | map({
      engine: .engine,
      ttft_ms:           ([.runs[].ttft_ms]           | stats),
      tok_per_sec:       ([.runs[].tok_per_sec]       | stats),
      total_ms:          ([.runs[].total_ms]          | stats),
      completion_tokens: ([.runs[].completion_tokens] | stats)
    }) as $st |

    # ── header ──
    "# \($title)", "",
    "**Date:** \($date)  ",
    "**Model:** `\($model)`  ",
    $prompt_desc,
    "**Runs:** \($runs) (+ \($warmup) warmup) &nbsp;|&nbsp; max_tokens: \($max_tokens) &nbsp;|&nbsp; temp: \($temp) &nbsp;|&nbsp; seed: \($seed)",
    (if $extra != "" then $extra else empty end),
    "",

    # ── metric tables ──
    (
      [["TTFT (ms)","ttft_ms"," ms",1],
       ["Tok/s","tok_per_sec","",1],
       ["Total (ms)","total_ms"," ms",1],
       ["Tokens","completion_tokens","",0]][]
      | . as [$t,$f,$u,$d] |
      "## \($t)", "",
      (["Engine","mean","median","min","max"] | md_row),
      (["Engine","mean","median","min","max"] | md_sep),
      ($st[] | [
        .engine,
        (.[$f].mean   | fmt($d)) + $u,
        (.[$f].median | fmt($d)) + $u,
        (.[$f].min    | fmt($d)) + $u,
        (.[$f].max    | fmt($d)) + $u
      ] | md_row),
      ""
    ),

    # ── deltas ──
    "## Deltas (mean)", "",
    "> Negative TTFT/total = faster. Positive tok/s = higher throughput.", "",
    (["Comparison","TTFT","tok/s","total"] | md_row),
    (["Comparison","TTFT","tok/s","total"] | md_sep),
    (
      $pairs[] as [$a,$b] |
      ($st | map(select(.engine==$a))[0]) as $ea |
      ($st | map(select(.engine==$b))[0]) as $eb |
      [
        "\($a) vs \($b)",
        ([$ea.ttft_ms.mean,     $eb.ttft_ms.mean]     | pct),
        ([$ea.tok_per_sec.mean, $eb.tok_per_sec.mean]  | pct),
        ([$ea.total_ms.mean,    $eb.total_ms.mean]     | pct)
      ] | md_row
    ),
    "",
    "---",
    "",
    "> **Note on token counts:** `completion_tokens` may differ by ±1 between engines.",
    "> mlx-engine applies `max_tokens` as an exclusive bound; spindll as inclusive.",
    "> The Python MLX vs Swift MLX tokenizers may also split text differently at word",
    "> boundaries. This introduces a ~0.5% systematic bias in tok/s and total time",
    "> at the token cap — TTFT is unaffected.",
    ""
    ' "$json" > "$output"

    info "results -> $output"
}

write_text_file() {
    local json="$1" base="$2"   # base = output path without .md
    local out="${base}.txt"
    jq -r '
      .engines[] |
      "# \(.engine)\n",
      (.runs | to_entries[] |
        "=== Run \(.key + 1) ===\nPrompt: \(.value.prompt)\n\n\(.value.text)\n"
      )
    ' "$json" > "$out"
    info "text   -> $out"
}

# ── Modes ─────────────────────────────────────────────────────────────────────

mode_compare() {
    sep
    info "Phase 1/3 -- mlx-engine"
    start_mlx
    run_bench mlx > "$WORK/mlx.json"
    stop_mlx
    cooldown

    sep
    info "Phase 2/3 -- spindll HTTP"
    start_spindll
    run_bench spin-http > "$WORK/spin-http.json"
    stop_spindll
    cooldown

    sep
    info "Phase 3/3 -- spindll gRPC"
    start_spindll
    run_bench spin-grpc > "$WORK/spin-grpc.json"
    stop_spindll

    jq -s '{engines: [.[].engines[]]}' \
        "$WORK/mlx.json" "$WORK/spin-http.json" "$WORK/spin-grpc.json" > "$WORK/merged.json"

    local out="${OUTPUT:-$RESULTS_DIR/$(date +%Y-%m-%d)_$(slug "$MODEL").md}"
    local pairs='[["spindll-http","mlx-engine"],["spindll-grpc","mlx-engine"],["spindll-grpc","spindll-http"]]'
    generate_report "$WORK/merged.json" "$out" "Inference Engine Benchmark" "$pairs"
    write_text_file "$WORK/merged.json" "${out%.md}"
}

mode_spindll() {
    sep
    info "Phase 1/2 -- spindll HTTP"
    start_spindll
    run_bench spin-http > "$WORK/spin-http.json"
    stop_spindll
    cooldown

    sep
    info "Phase 2/2 -- spindll gRPC"
    start_spindll
    run_bench spin-grpc > "$WORK/spin-grpc.json"
    stop_spindll

    jq -s '{engines: [.[].engines[]]}' \
        "$WORK/spin-http.json" "$WORK/spin-grpc.json" > "$WORK/spin.json"

    local out="${OUTPUT:-$RESULTS_DIR/$(date +%Y-%m-%d)_$(slug "$MODEL").md}"
    local pairs='[["spindll-grpc","spindll-http"]]'
    generate_report "$WORK/spin.json" "$out" "spindll Benchmark" "$pairs"
    write_text_file "$WORK/spin.json" "${out%.md}"
}

# ── Before/after mode ─────────────────────────────────────────────────────────

build_ref() {
    local ref="$1" label="$2" out_dir="$3"
    info "building $label ($ref) ..."
    local worktree="$WORK/wt-$label"
    local added=false
    git worktree add -q "$worktree" "$ref"
    added=true
    local feats
    feats="$(build_features)"
    if ! (cd "$worktree" && cargo build --release --bin spindll --features "$feats" 2>"$WORK/build-$label.log"); then
        $added && git worktree remove -f "$worktree" 2>/dev/null || true
        die "build failed for $ref (see $WORK/build-$label.log)"
    fi
    cp "$worktree/target/release/spindll" "$out_dir/spindll-$label"
    # Copy the Metal shader library so the MLX backend can find it next to the binary
    if [[ -f "$worktree/target/release/mlx.metallib" ]]; then
        cp "$worktree/target/release/mlx.metallib" "$out_dir/"
    fi
    $added && git worktree remove -f "$worktree" 2>/dev/null || true
    info "built $out_dir/spindll-$label"
}

# ── Before / after, in pairs ──────────────────────────────────────────────────
#
# Both builds run side by side, and the gate alternates single requests between
# them: after the warm-ups, each pair sends one request to base and one to
# head, back to back, in an order a seeded coin picks. Heat, other programs and
# the time of day then reach both builds alike. Run one after the other, as
# this mode did before, they passed for a difference between the builds.
# bench-pairs (src/bin/bench_pairs.rs) judges the pairs.

# Start one build of the pair on the first free ports at or above the given
# ones. Sets PAIR_PID, PAIR_HTTP and PAIR_GRPC.
start_pair_server() {
    local bin="$1" label="$2"
    PAIR_HTTP="$(next_free_local_port "$3")"
    PAIR_GRPC="$(next_free_local_port "$4")"
    if [[ "$PAIR_GRPC" == "$PAIR_HTTP" ]]; then
        PAIR_GRPC="$(next_free_local_port "$((PAIR_GRPC + 1))")"
    fi
    info "starting $label: $bin serve --port $PAIR_GRPC --http-port $PAIR_HTTP"
    "$bin" serve --port "$PAIR_GRPC" --http-port "$PAIR_HTTP" >"$WORK/spindll-$label.log" 2>&1 &
    PAIR_PID=$!
    PAIR_PIDS="$PAIR_PIDS $PAIR_PID"
    wait_http "http://localhost:$PAIR_HTTP" "$label" 60 \
        || die "$label did not start: $(tail -n 3 "$WORK/spindll-$label.log")"
}

stop_pair_servers() {
    local pid
    for pid in $PAIR_PIDS; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    PAIR_PIDS=""
}

# The prompt for pair N: the Nth of --prompts, cycling. Empty without
# --prompts, which leaves the bench client's first built-in prompt.
pair_prompt() {
    [[ -n "$PROMPTS" ]] || return 0
    local count
    count="$(printf '%s' "$PROMPTS" | awk -F, '{print NF}')"
    printf '%s' "$PROMPTS" | cut -d, -f"$(( ($1 - 1) % count + 1 ))"
}

# Requests to one build of the pair, the bench client's JSON on stdout.
bench_pair_side() {
    local url="$1" grpc_port="$2" runs="$3" warmup="$4" prompts="$5"
    local cmd=(
        "$BENCH_BIN"
        --phase "spin-$PROTOCOL"
        --model "$MODEL"
        --runs "$runs"
        --warmup "$warmup"
        --max-tokens "$MAX_TOKENS"
        --temperature "$TEMPERATURE"
        --top-p "$TOP_P"
        --top-k "$TOP_K"
        --seed "$SEED"
        --url-spin "$url"
        --grpc-host localhost
        --grpc-port "$grpc_port"
        --json
    )
    [[ -n "$prompts" ]] && cmd+=(--prompts "$prompts")
    "${cmd[@]}" 2>>"$WORK/bench.log"
}

# A run with no tokens: a server that can't load the model still answers 200
# and puts the error in the stream, which the bench client doesn't show. Ask
# it once more and show what it says.
no_reply() {
    local side="$1" url="$2" answer
    answer="$(jq -n --arg m "$MODEL" '{model: $m, messages: [{role: "user", content: "Say hello."}], max_tokens: 8}' \
        | curl -s --max-time 60 "$url/v1/chat/completions" -H 'Content-Type: application/json' -d @- \
        | head -c 400 || true)"
    die "$side sent no tokens; asked again, it answered: $answer"
}

mode_before_after() {
    local bin_base="" bin_head=""

    # Resolve binaries: explicit paths take priority over git refs
    if [[ -n "$BASE_BIN" ]]; then
        [[ -x "$BASE_BIN" ]] || die "base binary not found: $BASE_BIN"
        bin_base="$BASE_BIN"
    elif [[ -n "$BASE_REF" ]]; then
        mkdir -p "$WORK/bins"
        build_ref "$BASE_REF" "base" "$WORK/bins"
        bin_base="$WORK/bins/spindll-base"
    else
        die "before-after mode requires --base-ref or --base-bin"
    fi

    if [[ -n "$HEAD_BIN" ]]; then
        [[ -x "$HEAD_BIN" ]] || die "head binary not found: $HEAD_BIN"
        bin_head="$HEAD_BIN"
    elif [[ -n "$HEAD_REF" ]]; then
        mkdir -p "$WORK/bins"
        build_ref "$HEAD_REF" "head" "$WORK/bins"
        bin_head="$WORK/bins/spindll-head"
    else
        # Default: use the already-built release binary
        bin_head="$SPINDLL_BIN"
        [[ -x "$bin_head" ]] || die "head binary not found: $bin_head (build with cargo build --release)"
    fi

    sep
    start_pair_server "$bin_base" base "$HTTP_PORT" "$SPIN_PORT"
    local base_url="http://localhost:$PAIR_HTTP" base_grpc="$PAIR_GRPC"
    start_pair_server "$bin_head" head "$((PAIR_HTTP + 1))" "$((PAIR_GRPC + 1))"
    local head_url="http://localhost:$PAIR_HTTP" head_grpc="$PAIR_GRPC"

    sep
    info "warming up: $WARMUP runs on each build ..."
    bench_pair_side "$base_url" "$base_grpc" 0 "$WARMUP" "$PROMPTS" >/dev/null \
        || die "base warm-up failed: $(tail -n 3 "$WORK/bench.log")"
    bench_pair_side "$head_url" "$head_grpc" 0 "$WARMUP" "$PROMPTS" >/dev/null \
        || die "head warm-up failed: $(tail -n 3 "$WORK/bench.log")"

    local out="${OUTPUT:-$RESULTS_DIR/$(date +%Y-%m-%d)_before-after_$(slug "$MODEL").md}"
    local runs_file="${out%.md}.jsonl"
    mkdir -p "$(dirname "$out")"
    : >"$runs_file"

    RANDOM="$SEED"
    local k side first second position url grpc prompt
    for ((k = 1; k <= PAIRS; k++)); do
        if ((RANDOM % 2)); then first=head second=base; else first=base second=head; fi
        prompt="$(pair_prompt "$k")"
        position=0
        for side in "$first" "$second"; do
            position=$((position + 1))
            if [[ "$side" == base ]]; then url="$base_url" grpc="$base_grpc"; else url="$head_url" grpc="$head_grpc"; fi
            bench_pair_side "$url" "$grpc" 1 0 "$prompt" \
                | jq -c --argjson pair "$k" --arg side "$side" --argjson position "$position" \
                    '.engines[0].runs[0] + {pair: $pair, side: $side, position: $position}' >>"$runs_file" \
                || die "pair $k, $side failed: $(tail -n 3 "$WORK/bench.log")"
            tail -n 1 "$runs_file" | jq -e '.completion_tokens > 0' >/dev/null || no_reply "$side" "$url"
        done
        info "pair $k/$PAIRS: $(tail -n 2 "$runs_file" \
            | jq -rs 'map("\(.side) \((.tok_per_sec * 10 | round) / 10) tok/s") | join(", ")')"
    done
    stop_pair_servers

    local analysis verdict=0
    analysis="$("$PAIRS_BIN" "$runs_file" --threshold "$REGRESSION_THRESHOLD" --seed "$SEED")" || verdict=$?
    ((verdict <= 2)) || die "bench-pairs could not read the runs in $runs_file"

    local prompt_line="the bench client's first built-in prompt"
    [[ -n "$PROMPTS" ]] && prompt_line="--prompts, one a pair in turn"
    {
        printf '# Before / After Benchmark\n\n'
        printf '**Date:** %s  \n' "$(date '+%Y-%m-%d %H:%M')"
        printf '**Model:** `%s` over %s  \n' "$MODEL" "$PROTOCOL"
        if [[ -n "$BASE_BIN" ]]; then printf '**Base bin:** `%s`  \n' "$BASE_BIN"; else printf '**Base:** `%s`  \n' "$BASE_REF"; fi
        if [[ -n "$HEAD_BIN" ]]; then
            printf '**Head bin:** `%s`  \n' "$HEAD_BIN"
        elif [[ -n "$HEAD_REF" ]]; then
            printf '**Head:** `%s`  \n' "$HEAD_REF"
        else
            printf '**Head bin:** `%s`  \n' "$bin_head"
        fi
        printf '**Workload:** %s, up to %s tokens, temperature %s, seed %s, %s warm-up runs on each build  \n' \
            "$prompt_line" "$MAX_TOKENS" "$TEMPERATURE" "$SEED" "$WARMUP"
        printf '**Runs:** `%s`, every request with its reply\n\n' "$(basename "$runs_file")"
        printf '%s\n' "$analysis"
    } >"$out"

    echo
    sep
    printf '%s\n' "$analysis" | tail -n 1 | sed -e 's/\*\*//g' -e 's/^/  /'
    info "report: $out"
    ((verdict == 0)) || exit "$verdict"
}

# ── CLI ───────────────────────────────────────────────────────────────────────

usage() {
    cat <<'EOF'
Usage: bench/run.sh --model MODEL [options]

Modes:
  --mode compare        mlx-engine vs spindll (default)
  --mode spindll        spindll HTTP + gRPC only
  --mode before-after   compare two spindll builds side by side, in pairs (merge gate)

Required:
  --model MODEL         model name sent to all engines

Before/after options (--mode before-after):
  --base-ref REF        git ref for baseline (e.g. next, main, commit SHA)
  --head-ref REF        git ref for candidate (default: current release build)
  --base-bin PATH       pre-built baseline binary (skips build, overrides --base-ref)
  --head-bin PATH       pre-built candidate binary (skips build, overrides --head-ref)
  --protocol PROTO      http or grpc (default: http)
  --pairs N             base/head request pairs after the warm-ups (default: 20)
  --threshold N         decode tok/s drop, in %, that fails the gate (default: 5)

  Both builds run at once, so the model must fit in memory twice. Exit code:
  0 pass, 1 regression (a drop past --threshold whose 95% interval is below
  zero), 2 rerun (the machine changed while the gate ran).

Engine:
  --spindll-bin PATH    spindll binary (default: target/release/spindll)
  --url-mlx URL         mlx-engine URL (default: http://localhost:1234)
  --url-spin URL        spindll HTTP URL (default: http://localhost:8080)
  --grpc-host HOST      spindll gRPC host (default: localhost)
  --grpc-port PORT      spindll gRPC port (default: 50051)
  --http-port PORT      spindll HTTP serve port (default: 8080)
  --spin-port PORT      spindll gRPC serve port (default: 50051)

Workload:
  --runs N              measured runs per engine, compare and spindll modes (default: 10)
  --warmup N            warmup runs discarded, per engine or build (default: 3)
  --max-tokens N        max completion tokens (default: 200)
  --temperature F       sampling temperature (default: 0.0)
  --top-p F             nucleus sampling (default: 0.95)
  --top-k N             top-k sampling (default: 40)
  --seed N              RNG seed (default: 42)
  --prompts P,P,...     comma-separated prompts (default: 4-prompt built-in pool)
  --cooldown N          seconds between phases (default: 5)

Output:
  --output PATH         markdown output path (default: bench/results/...)

Examples:
  # Compare next branch vs current branch (builds both)
  bench/run.sh --model MODEL --mode before-after --base-ref next --head-ref HEAD

  # Compare two pre-built binaries
  bench/run.sh --model MODEL --mode before-after --base-bin ./old --head-bin ./new

  # Use as merge gate with 3% threshold
  bench/run.sh --model MODEL --mode before-after --base-ref next --threshold 3
EOF
    exit 0
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --model)       MODEL="$2";       shift 2;;
            --mode)        MODE="$2";        shift 2;;
            --runs)        RUNS="$2";        shift 2;;
            --warmup)      WARMUP="$2";      shift 2;;
            --max-tokens)  MAX_TOKENS="$2";  shift 2;;
            --temperature) TEMPERATURE="$2"; shift 2;;
            --top-p)       TOP_P="$2";       shift 2;;
            --top-k)       TOP_K="$2";       shift 2;;
            --seed)        SEED="$2";        shift 2;;
            --cooldown)    COOLDOWN="$2";    shift 2;;
            --prompts)     PROMPTS="$2";     shift 2;;
            --url-mlx)     URL_MLX="$2";     shift 2;;
            --url-spin)    URL_SPIN="$2";    URL_SPIN_EXPLICIT=true; shift 2;;
            --grpc-host)   GRPC_HOST="$2";   shift 2;;
            --grpc-port)   GRPC_PORT="$2";   GRPC_PORT_EXPLICIT=true; shift 2;;
            --http-port)   HTTP_PORT="$2";   shift 2;;
            --spin-port)   SPIN_PORT="$2";   shift 2;;
            --spindll-bin) SPINDLL_BIN="$2"; shift 2;;
            --base-ref)    BASE_REF="$2";    shift 2;;
            --head-ref)    HEAD_REF="$2";    shift 2;;
            --base-bin)    BASE_BIN="$2";    shift 2;;
            --head-bin)    HEAD_BIN="$2";    shift 2;;
            --protocol)    PROTOCOL="$2";    shift 2;;
            --pairs)       PAIRS="$2";       shift 2;;
            --threshold)   REGRESSION_THRESHOLD="$2"; shift 2;;
            --output)      OUTPUT="$2";      shift 2;;
            -h|--help)     usage;;
            *)             die "unknown option: $1";;
        esac
    done
    [[ -n "$MODEL" ]] || die "--model is required (try --help)"
    if [[ "$MODE" == "before-after" ]] && { ! [[ "$PAIRS" =~ ^[0-9]+$ ]] || ((PAIRS < 6)); }; then
        die "--pairs must be 6 or more: the gate compares the first half of the pairs with the second"
    fi

    # Keep localhost defaults in sync with port overrides, but do not
    # overwrite explicitly provided benchmark endpoints.
    if ! $URL_SPIN_EXPLICIT; then
        URL_SPIN="http://localhost:${HTTP_PORT}"
    fi
    if ! $GRPC_PORT_EXPLICIT; then
        GRPC_PORT="$SPIN_PORT"
    fi
}

# ── Main ──────────────────────────────────────────────────────────────────────

main() {
    parse_args "$@"

    command -v jq   >/dev/null || die "jq required: brew install jq"
    command -v curl >/dev/null || die "curl required"
    [[ "$TOP_K" == "40" ]] || die "--top-k must remain 40: the HTTP benchmark path cannot override top_k, so non-default values would invalidate comparisons"

    WORK="$(mktemp -d)"
    ensure_bench
    ensure_spindll

    echo
    echo "  model:    $MODEL"
    echo "  mode:     $MODE"
    if [[ "$MODE" == "before-after" ]]; then
        echo "  pairs:    $PAIRS (+ $WARMUP warmup runs on each build)"
    else
        echo "  runs:     $RUNS (+ $WARMUP warmup)"
        echo "  cooldown: ${COOLDOWN}s between phases"
    fi
    sep

    if [[ "$MODE" == "compare" ]]; then
        if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
            die "compare mode requires macOS Apple Silicon (mlx-engine). Use --mode spindll or --mode before-after on this platform."
        fi
    fi

    case "$MODE" in
        compare)      mode_compare;;
        spindll)      mode_spindll;;
        before-after) mode_before_after;;
        *)            die "unknown mode: $MODE (use compare, spindll, or before-after)";;
    esac
}

main "$@"
