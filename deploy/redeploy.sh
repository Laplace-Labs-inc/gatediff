#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

PROJECT="pitspec-biz-01"
ZONE="asia-northeast3-a"
INSTANCE="pitspec-prod-01"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARBALL="/tmp/gatediff-release.tar.gz"

echo "[1/4] Building static Go Linux binary (CGO_ENABLED=0)..."
mkdir -p "$ROOT_DIR/dist"
(cd "$ROOT_DIR" && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o dist/gatediff-server ./cmd/gatediff-server)

echo "[2/4] Packaging GateDiff binary..."
tar -czf "$TARBALL" -C "$ROOT_DIR/dist" gatediff-server

echo "[3/4] Uploading release to $INSTANCE ($ZONE)..."
SSH_FLAGS=()
if ! gcloud compute scp --project="$PROJECT" --zone="$ZONE" --quiet \
  "$TARBALL" "${INSTANCE}:/tmp/gatediff-release.tar.gz" 2>/dev/null; then
  echo "  -> Direct SCP unavailable; using IAP tunnel..."
  SSH_FLAGS=(--tunnel-through-iap)
  gcloud compute scp --project="$PROJECT" --zone="$ZONE" --tunnel-through-iap --quiet \
    "$TARBALL" "${INSTANCE}:/tmp/gatediff-release.tar.gz"
fi

echo "[4/4] Installing isolated gatediff.service on $INSTANCE..."
gcloud compute ssh "$INSTANCE" --project="$PROJECT" --zone="$ZONE" "${SSH_FLAGS[@]}" --quiet --command="
  set -euo pipefail
  id -u gatediff >/dev/null 2>&1 || sudo useradd --system --no-create-home --shell /usr/sbin/nologin gatediff
  sudo mkdir -p /opt/gatediff /var/lib/gatediff /etc/gatediff
  sudo tar -xzf /tmp/gatediff-release.tar.gz -C /opt/gatediff
  sudo rm -f /tmp/gatediff-release.tar.gz
  sudo chmod 755 /opt/gatediff/gatediff-server
  sudo chown -R root:gatediff /opt/gatediff
  sudo chown -R gatediff:gatediff /var/lib/gatediff

  if [ ! -f /etc/gatediff/gatediff.env ]; then
    sudo python3 - <<'PY'
import secrets
from pathlib import Path

tg_token = ''
tg_chat = ''
pitspec_env = Path('/etc/pitspec/pitspec.env')
if pitspec_env.exists():
    for line in pitspec_env.read_text(encoding='utf-8').splitlines():
        if line.startswith('PITSPEC_TELEGRAM_BOT_TOKEN='):
            tg_token = line.split('=', 1)[1].strip()
        elif line.startswith('PITSPEC_TELEGRAM_CHAT_ID='):
            tg_chat = line.split('=', 1)[1].strip()

admin_tok = secrets.token_hex(24)
lines = [
    'HOST=127.0.0.1',
    'PORT=8101',
    'GATEDIFF_DATA_DIR=/var/lib/gatediff',
    f'GATEDIFF_ADMIN_TOKEN={admin_tok}',
]
if tg_token and tg_chat:
    lines.append(f'GATEDIFF_TELEGRAM_BOT_TOKEN={tg_token}')
    lines.append(f'GATEDIFF_TELEGRAM_CHAT_ID={tg_chat}')
Path('/etc/gatediff/gatediff.env').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('Created /etc/gatediff/gatediff.env (telegram_wired=' + str(bool(tg_token and tg_chat)) + ')')
PY
    sudo chown root:gatediff /etc/gatediff/gatediff.env
    sudo chmod 640 /etc/gatediff/gatediff.env
  fi

  sudo tee /etc/systemd/system/gatediff.service >/dev/null <<'EOF'
[Unit]
Description=GateDiff Zero-Noise PR Security Auditor (Go Static Binary)
After=network.target

[Service]
Type=simple
User=gatediff
Group=gatediff
WorkingDirectory=/opt/gatediff
EnvironmentFile=/etc/gatediff/gatediff.env
ExecStart=/opt/gatediff/gatediff-server
Restart=always
RestartSec=2
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ReadWritePaths=/var/lib/gatediff

[Install]
WantedBy=multi-user.target
EOF

  sudo systemctl daemon-reload
  sudo systemctl enable gatediff >/dev/null 2>&1 || true
  sudo systemctl restart gatediff
  sleep 1
  curl -fsS http://127.0.0.1:8101/healthz
  echo ''
"
echo "GateDiff redeploy complete!"
