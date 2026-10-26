# Deploying Will-O to a GPU server

Everything here assumes Ubuntu 22.04+ with an NVIDIA GPU, serving the widget
on `willowhealthmedia.org`. Adjust paths if you put the project elsewhere.

## What actually gets copied

The project is **49 MB**. The model is **not** in it and must not be: Qwen3-8B
is 5.4 GB of weights that Ollama manages in its own store, and committing them
would make every clone of this repo a 5 GB download for no benefit — `ollama
pull` fetches the identical file.

So the deploy is: copy 49 MB, install two programs, pull one model.

```
willo/          49 MB total
├── index/      27 MB   rebuilt on the server anyway (see step 5)
├── corpus/    7.9 MB   ditto
├── widget/    6.6 MB   the three videos; these DO need to travel
└── the rest   ~500 KB  all the actual code
```

## Sizing the machine

| | minimum | why |
|---|---|---|
| GPU VRAM | **8 GB** | Q4_K_M is 5.4 GB plus ~1.5 GB of context. Measured: at 8 GB it sits 100% on GPU at 62–73 tok/s. Q8_0 needs 12 GB — on a bigger card, use it. |
| RAM | 8 GB | the embedding model (bge-small) runs on CPU alongside |
| Disk | 20 GB | 8 GB Ollama + model, plus room for a second model during an upgrade |

**Without a GPU this will not work acceptably.** Measured on CPU/GPU split:
7.3 tok/s, roughly 13 seconds per answer. If the box has no GPU, set
`WILLO_PROVIDER=anthropic` instead — the provider layer supports it and needs
no weights at all.

## Steps

### 0. The short version

Steps 1-5 are automated:

```bash
bash deploy/setup.sh          # add --q8 on a 12 GB+ card
```

It installs Ollama, pulls the model, creates the venv, installs dependencies
and builds the index -- checking each first, so it is safe to re-run. It stops
before the systemd units, the env file and nginx, because those need decisions
it should not make for you: a service user, a hostname, a certificate. Those
are steps 6-8 below.

The rest of this file is what `setup.sh` does, in case you would rather do it
by hand or need to debug a step that failed.

### 1. System packages

```bash
sudo apt update && sudo apt install -y python3.12 python3.12-venv python3-pip nginx
nvidia-smi          # must print your GPU. If it does not, stop and fix drivers first.
```

### 2. Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama
ollama --version
```

The installer registers Ollama as a systemd service, so it survives reboots
and restarts itself if it dies. That is the behaviour you want and the reason
not to run `ollama serve` by hand.

### 3. The model

```bash
ollama pull hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M
ollama ps           # confirm: "100% GPU". Anything else means it did not fit.
```

`ollama ps` is the check that matters. A model reported as `59%/41% CPU/GPU`
is the slow configuration, and nothing else will tell you.

### 4. The project

```bash
sudo mkdir -p /opt/willo && sudo chown $USER /opt/willo
# copy the 49 MB project here (rsync, scp, git clone — whatever you prefer)
cd /opt/willo
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

### 5. Build the index on the server

```bash
python scripts/update.py --full --dashboards
```

Copying `index/` from Windows would also work, but rebuilding is better: it
proves the WordPress API is reachable from this machine, which is the thing
the nightly timer depends on. Takes a few minutes, mostly embedding.

### 6. Configuration

```bash
sudo install -m 600 -o willo -g willo deploy/willo.env.example /etc/willo.env
sudo sed -i "s/^WILLO_MEMORY_SECRET=$/WILLO_MEMORY_SECRET=$(openssl rand -hex 32)/" /etc/willo.env
sudo nano /etc/willo.env          # set WILLO_HEALTH_TOKEN at minimum
```

The second line gives the server its own key for the conversation memory the
widget carries (`service/session_memory.py`), so readers' conversations
survive restarts and redeploys. Run it once; it only fills an empty value.
Keep the key when moving to a new machine: a new key ends every open
conversation's memory (readers simply start a fresh conversation).

Never commit this file. `deploy/willo.env.example` documents every variable.

### 7. Services

```bash
sudo useradd --system --home /opt/willo willo && sudo chown -R willo:willo /opt/willo
sudo cp deploy/willo-api.service deploy/willo-update.service deploy/willo-update.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now willo-api.service willo-update.timer
systemctl status willo-api
systemctl list-timers willo-update    # confirm the 01:00 and 05:00 runs
```

### 8. Reverse proxy and TLS

```bash
sudo cp deploy/nginx-willo.conf /etc/nginx/sites-available/willo
sudo ln -s /etc/nginx/sites-available/willo /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d api.willowhealthmedia.org
```

The API listens on `127.0.0.1:8079` only. Nginx is what faces the internet,
and it is also what terminates TLS — which is not optional: the widget will be
loaded over HTTPS, and a browser refuses to let an HTTPS page call an HTTP API.

### 9. Point the widget at it

On WordPress, the embed becomes:

```html
<script src="/willo/willo-widget.js?v=2026-09-16a" defer
        data-api="https://api.willowhealthmedia.org"
        data-video-idle="/willo/will-o-still.mp4"
        data-video-hover="/willo/will-o-speaking.mp4"
        data-video-smile="/willo/will-o-smiling.mp4"></script>
```

Keep the `?v=` and bump it whenever the widget changes — a reader's browser
caches the file aggressively and will otherwise keep running the old copy
long after you have deployed a fix.

## Verifying

```bash
curl -s localhost:8079/health | python3 -m json.tool
curl -s -X POST localhost:8079/ask -H 'Content-Type: application/json' \
     -d '{"question":"Has Willow covered teenage pregnancy in Narok?"}'
```

Then from a browser on the live site: open an article, confirm the launcher
appears, ask something, and check the Network tab shows `POST /ask → 200`.

## Concurrency: the thing most likely to surprise you

**Ollama answers one request at a time by default.** Ten readers asking at once
join a queue, and the tenth waits for nine answers. This is different from the
Anthropic provider, where concurrency was someone else's problem.

`OLLAMA_NUM_PARALLEL` in `/etc/willo.env` raises it, but each parallel slot
needs its own context memory on the GPU — on an 8 GB card, 2 is realistic, 4 is
not. If Willow's traffic outgrows that, the answer is a bigger GPU or the
Anthropic provider, not more uvicorn workers: **`--workers 1` is still
mandatory** because sessions, the rate limiter and the daily cap are all
process-local.

## Updating a running deployment

```bash
cd /opt/willo && git pull            # or rsync the new files
sudo systemctl restart willo-api
```

The corpus updates itself on the timer; you only restart for code changes.
Python reads source once at startup, so an edited file changes nothing until
the service restarts.
