#!/usr/bin/env bash
# Interactive SignPulse Launcher:
#   ./go_live.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HF_URL="https://abhishek312004-signpulse-asl.hf.space/app"
LOCAL_URL="http://localhost:8000"

echo "================================================================="
echo "  🤟 SignPulse — Choose Launch Mode"
echo "================================================================="
echo "  1) Run Locally                -> $LOCAL_URL"
echo "  2) Deploy on Web (HuggingFace)-> $HF_URL"
echo "  3) Run on Cloudflare Tunnel   -> https://....trycloudflare.com"
echo "================================================================="

CHOICE="${1:-}"
if [ -z "$CHOICE" ]; then
    read -rp "Enter option [1, 2, or 3]: " CHOICE
fi

case "$CHOICE" in
    1)
        echo ""
        echo "================================================================="
        echo "  Running SignPulse Locally"
        echo "  Web UI   : $LOCAL_URL"
        echo "  API Docs : $LOCAL_URL/docs"
        echo "  Health   : $LOCAL_URL/health"
        echo "  Press Ctrl+C to stop."
        echo "================================================================="
        exec ./.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
        ;;
    2)
        echo ""
        echo "================================================================="
        echo "  Deploying SignPulse to Hugging Face Spaces..."
        echo "================================================================="
        ./.venv/bin/python scripts/deploy_hf.py
        echo ""
        echo "================================================================="
        echo "  Deployment Pushed!"
        echo "  Live Web Link : $HF_URL"
        echo "  Space Status  : https://huggingface.co/spaces/abhishek312004/signpulse-asl"
        echo "================================================================="
        ;;
    3)
        if ! command -v cloudflared >/dev/null 2>&1; then
            echo "Installing cloudflared via Homebrew..."
            brew install cloudflared
        fi

        echo ""
        echo "================================================================="
        echo "  Starting SignPulse + Cloudflare Tunnel..."
        echo "  Local Link      : $LOCAL_URL"
        echo "  Cloudflare Link : Look for https://....trycloudflare.com below"
        echo "  Press Ctrl+C to stop."
        echo "================================================================="

        ./.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 >/tmp/signpulse_server.log 2>&1 &
        SERVER_PID=$!

        cleanup() {
            echo ""
            echo "Stopping local SignPulse server..."
            kill "$SERVER_PID" >/dev/null 2>&1 || true
        }
        trap cleanup EXIT INT TERM

        sleep 2
        cloudflared tunnel --url http://localhost:8000
        ;;
    *)
        echo "Invalid option '$CHOICE'. Please run ./go_live.sh and choose 1, 2, or 3."
        exit 1
        ;;
esac
