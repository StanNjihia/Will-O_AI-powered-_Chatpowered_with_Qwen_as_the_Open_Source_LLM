#!/usr/bin/env bash
#
# Set up Will-O on a Linux GPU server.
#
#     bash deploy/setup.sh                 # Q4_K_M, 8 GB cards
#     bash deploy/setup.sh --q8            # Q8_0, needs 12 GB+
#     bash deploy/setup.sh --skip-index    # index/ was copied from elsewhere
#
# Installs what is missing and leaves alone what is not. Safe to re-run: every
# step checks first, so a second run costs seconds rather than another 5 GB
# download. That matters, because the usual reason to re-run a setup script is
# that something went wrong the first time.
#
# It deliberately stops short of installing systemd units and nginx. Those need
# decisions this script should not make on your behalf -- a service user, a
# hostname, a certificate -- and they are laid out step by step in
# deploy/README.md.

set -euo pipefail

QUANT="Q4_K_M"
SKIP_INDEX=0
for arg in "$@"; do
    case "$arg" in
        --q8)         QUANT="Q8_0" ;;
        --skip-index) SKIP_INDEX=1 ;;
        -h|--help)    sed -n '3,18p' "$0"; exit 0 ;;
        *)            echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

MODEL="hf.co/Qwen/Qwen3-8B-GGUF:${QUANT}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

steps=0
skipped=0
step() { steps=$((steps+1)); printf '\n\033[36m[%d] %s\033[0m\n' "$steps" "$1"; }
good() { printf '    \033[32mok\033[0m   %s\n' "$1"; }
skip() { skipped=$((skipped+1)); printf '    \033[90m--   %s (already done)\033[0m\n' "$1"; }
warn() { printf '    \033[33m!\033[0m    %s\n' "$1"; }
die()  { printf '    \033[31mFAIL\033[0m %s\n' "$1"; exit 1; }

echo "Will-O setup -- $ROOT"
echo "Model: $MODEL"

# ---------------------------------------------------------------------------
step "Python"
PY=""
for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
[ -n "$PY" ] || die "no python3 found. apt install python3.12 python3.12-venv"
PYVER="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
case "$PYVER" in
    3.1[1-9]|3.[2-9]*) good "$PY $PYVER" ;;
    *) die "Python $PYVER is too old; 3.11+ required" ;;
esac

# ---------------------------------------------------------------------------
step "GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
    good "$GPU"
    VRAM="$(echo "$GPU" | grep -oE '[0-9]+ MiB' | grep -oE '[0-9]+' || echo 0)"
    NEED=7000; [ "$QUANT" = "Q8_0" ] && NEED=11000
    if [ "$VRAM" -gt 0 ] && [ "$VRAM" -lt "$NEED" ]; then
        warn "$QUANT needs roughly ${NEED}MiB and this card has ${VRAM}MiB. Ollama will"
        warn "split the model across CPU and generation drops to single digits per second."
    fi
else
    warn "no NVIDIA GPU detected. Qwen on CPU is ~7 tokens/sec, about 13 seconds an"
    warn "answer -- not viable for readers. Consider WILLO_PROVIDER=anthropic instead."
fi

# ---------------------------------------------------------------------------
step "Ollama"
if command -v ollama >/dev/null 2>&1; then
    skip "$(ollama --version 2>&1 | head -1)"
else
    echo "    installing from ollama.com (a few minutes)..."
    curl -fsSL https://ollama.com/install.sh | sh
    command -v ollama >/dev/null 2>&1 || die "ollama installed but is not on PATH"
    good "installed $(ollama --version 2>&1 | head -1)"
fi

# The installer registers a systemd unit, which is what you want: it survives
# reboots and restarts itself. Running `ollama serve` by hand does neither.
if command -v systemctl >/dev/null 2>&1; then
    if systemctl is-active --quiet ollama; then
        skip "ollama.service is running"
    else
        sudo systemctl enable --now ollama
        good "ollama.service enabled and started"
    fi
fi

for _ in $(seq 1 20); do
    curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
    sleep 2
done
curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 || die "ollama is not answering on :11434"

# ---------------------------------------------------------------------------
step "Model: $MODEL"
if ollama list 2>/dev/null | grep -qF "$MODEL"; then
    skip "already pulled"
else
    echo "    pulling (~5 GB, this is the slow step)..."
    ollama pull "$MODEL" || die "ollama pull failed"
    good "pulled"
fi

# The check that actually matters. Everything above passes on a box where the
# model does not fit in VRAM; only this says whether it landed on the GPU.
PLACEMENT="$(ollama ps 2>/dev/null | awk 'NR==2 {print $4, $5}')"
[ -n "$PLACEMENT" ] && echo "    placement: $PLACEMENT (want 100% GPU)"

# ---------------------------------------------------------------------------
step "Python environment"
if [ -d .venv ]; then
    skip ".venv exists"
else
    "$PY" -m venv .venv
    good "created .venv"
fi
# shellcheck disable=SC1091
. .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt || die "pip install failed"
good "requirements.txt satisfied"

# ---------------------------------------------------------------------------
step "Index"
if [ "$SKIP_INDEX" = "1" ]; then
    skip "--skip-index given"
elif [ -f index/willo.db ]; then
    skip "index/willo.db exists -- run scripts/update.py to refresh it"
else
    echo "    building from the WordPress API (a few minutes)..."
    python scripts/update.py --full --dashboards || die "index build failed"
    good "built"
fi

# ---------------------------------------------------------------------------
step "Configuration"
if [ -f /etc/willo.env ]; then
    skip "/etc/willo.env exists"
    if sudo grep -q '^WILLO_MEMORY_SECRET=$' /etc/willo.env; then
        # The conversation memory's signing key: made here, once, so it is
        # never forgotten on launch day. See service/session_memory.py.
        sudo sed -i "s/^WILLO_MEMORY_SECRET=$/WILLO_MEMORY_SECRET=$(openssl rand -hex 32)/" /etc/willo.env
        good "conversation memory key set"
    fi
else
    warn "no /etc/willo.env yet. Create it before starting the service:"
    warn "  sudo install -m 600 deploy/willo.env.example /etc/willo.env"
    warn "  sudo nano /etc/willo.env     # set WILLO_HEALTH_TOKEN at minimum"
    warn "  then run this script again: it sets the conversation memory key"
fi

# ---------------------------------------------------------------------------
step "Preflight"
python scripts/preflight.py || true

cat <<EOF

Setup finished: $steps steps, $skipped already done.

Still to do by hand (see deploy/README.md) -- these need decisions this script
should not make for you:
  1. /etc/willo.env         configuration and the health token
  2. systemd units          willo-api.service, willo-update.timer
  3. nginx + certbot        TLS, and the X-Forwarded-For headers the rate
                            limiter depends on

Try it now without any of that:
  .venv/bin/uvicorn service.app:app --host 127.0.0.1 --port 8079 --workers 1
EOF
