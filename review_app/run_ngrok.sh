#!/usr/bin/env bash
set -euo pipefail

app_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/fsdp-train"
config="$config_dir/ngrok.yml"

if ! command -v ngrok >/dev/null; then
    echo "Install ngrok on DGX before running this launcher." >&2
    exit 1
fi

umask 077
# Use the project file even if the login shell has a token for another project.
unset NGROK_AUTHTOKEN
if [[ "${1:-}" == "--setup" ]]; then
    if ! IFS= read -rsp 'Joint17 ngrok authtoken: ' joint17_token || [[ -z "$joint17_token" ]]; then
        printf '\nNo authtoken entered.\n' >&2
        exit 1
    fi
    printf '\n'
    mkdir -p "$config_dir"
    if [[ ! -e "$config" ]]; then
        install -m 600 "$app_dir/ngrok-agent.yml" "$config"
    fi
    chmod 600 "$config"
    ngrok config add-authtoken "$joint17_token" --config "$config"
    unset joint17_token
    ngrok config check --config "$config"
    exit
fi

if [[ ! -f "$config" ]]; then
    echo "Project config missing: $config. Run bash review_app/run_ngrok.sh --setup first." >&2
    exit 1
fi
: "${JOINT17_NGROK_URL:?Set JOINT17_NGROK_URL to your HTTPS endpoint from ngrok.}"
port="${JOINT17_PORT:-18501}"

if ! command -v curl >/dev/null; then
    echo "Install curl on DGX before running this launcher." >&2
    exit 1
fi
if [[ ! "$JOINT17_NGROK_URL" =~ ^https://[a-z0-9]+([.-][a-z0-9]+)+$ ]]; then
    echo "Use the HTTPS endpoint URL without a port, path, or trailing slash." >&2
    exit 1
fi
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port < 1024 || port > 65535 )); then
    echo "JOINT17_PORT must be between 1024 and 65535." >&2
    exit 1
fi

viewer_pid=
tunnel_pid=
cleanup() {
    for pid in "$tunnel_pid" "$viewer_pid"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

python - "$port" <<'PY'
import socket
import sys

port = sys.argv[1]
with socket.socket() as listener:
    try:
        listener.bind(("127.0.0.1", int(port)))
    except OSError as exc:
        sys.exit(f"Cannot use local port {port}: {exc}. Set JOINT17_PORT to a free port.")
PY

ngrok config check --config "$config"
export STREAMLIT_BROWSER_SERVER_ADDRESS="${JOINT17_NGROK_URL#https://}"
export STREAMLIT_BROWSER_SERVER_PORT=443
# The Streamlit process only needs the public hostname.
JOINT17_PUBLIC_VIEW=1 JOINT17_PORT="$port" bash "$app_dir/run_dgx.sh" &
viewer_pid=$!
upstream="http://127.0.0.1:$port"
for ((attempt = 0; attempt < 60; attempt++)); do
    if ! kill -0 "$viewer_pid" 2>/dev/null; then
        echo "The DGX viewer exited before it was ready." >&2
        exit 1
    fi
    if curl --noproxy '*' -fsS --max-time 1 "$upstream/_stcore/health" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done
if (( attempt == 60 )); then
    echo "The DGX viewer did not pass its health check." >&2
    exit 1
fi

ngrok http "$upstream" --config "$config" --url "$JOINT17_NGROK_URL" \
    --traffic-policy-file "$app_dir/ngrok-policy.yml" --inspect=false --log stdout &
tunnel_pid=$!
echo "Requested endpoint: $JOINT17_NGROK_URL. Keep this session running (Ctrl+C stops it)."
while kill -0 "$viewer_pid" 2>/dev/null && kill -0 "$tunnel_pid" 2>/dev/null; do
    sleep 1
done
echo "The viewer or ngrok stopped. Check the output above." >&2
exit 1
