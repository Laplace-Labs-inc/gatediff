#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

PROJECT="pitspec-biz-01"
ZONE="asia-northeast3-a"
INSTANCE="pitspec-prod-01"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARBALL="/tmp/gatediff-release.tar.gz"
SEED_V2="/home/jinhyeok/.gemini/antigravity/scratch/ternary-stream-os/outputs/l1_consensus_audit_v2.cart"
SEED_V1="/home/jinhyeok/.gemini/antigravity/scratch/ternary-stream-os/outputs/l1_consensus_audit.cart"

echo "[1/5] Building static Go Linux binaries (CGO_ENABLED=0)..."
mkdir -p "$ROOT_DIR/dist"
(cd "$ROOT_DIR" && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o dist/gatediff-server ./cmd/gatediff-server)
(cd "$ROOT_DIR" && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o dist/gatediff ./cmd/gatediff)

echo "[2/5] Building static Rust Linux binaries (x86_64-unknown-linux-musl: cart + cart-engine + Pingora cart-gateway)..."
(cd "$ROOT_DIR" && cargo build --release --target x86_64-unknown-linux-musl --bin cart --bin cart-engine --bin cart-gateway)
cp "$ROOT_DIR/target/x86_64-unknown-linux-musl/release/cart" "$ROOT_DIR/dist/cart"
cp "$ROOT_DIR/target/x86_64-unknown-linux-musl/release/cart-engine" "$ROOT_DIR/dist/cart-engine"
cp "$ROOT_DIR/target/x86_64-unknown-linux-musl/release/cart-gateway" "$ROOT_DIR/dist/cart-gateway"

echo "[3/5] Packaging binaries and base .cart seed..."
PKG_FILES=(gatediff-server cart cart-engine cart-gateway)
if [ -f "$ROOT_DIR/dist/seed_base_v3.cart" ]; then
  cp "$ROOT_DIR/dist/seed_base_v3.cart" "$ROOT_DIR/dist/seed_base.cart"
  PKG_FILES+=(seed_base.cart)
  echo "  -> Bundled V3 .cart seed ($(stat -c%s "$ROOT_DIR/dist/seed_base.cart") B)"
elif [ -f "$SEED_V2" ]; then
  cp "$SEED_V2" "$ROOT_DIR/dist/seed_base.cart"
  PKG_FILES+=(seed_base.cart)
  echo "  -> Bundled V2 .cart seed ($(stat -c%s "$ROOT_DIR/dist/seed_base.cart") B)"
elif [ -f "$SEED_V1" ]; then
  cp "$SEED_V1" "$ROOT_DIR/dist/seed_base.cart"
  PKG_FILES+=(seed_base.cart)
  echo "  -> Bundled V1 .cart seed ($(stat -c%s "$ROOT_DIR/dist/seed_base.cart") B)"
fi
tar -czf "$TARBALL" -C "$ROOT_DIR/dist" "${PKG_FILES[@]}"

echo "[4/5] Uploading release to $INSTANCE ($ZONE)..."
SSH_FLAGS=()
if ! gcloud compute scp --project="$PROJECT" --zone="$ZONE" --quiet \
  "$TARBALL" "${INSTANCE}:/tmp/gatediff-release.tar.gz" 2>/dev/null; then
  echo "  -> Direct SCP unavailable; using IAP tunnel..."
  SSH_FLAGS=(--tunnel-through-iap)
  gcloud compute scp --project="$PROJECT" --zone="$ZONE" --tunnel-through-iap --quiet \
    "$TARBALL" "${INSTANCE}:/tmp/gatediff-release.tar.gz"
fi

echo "[5/5] Installing gatediff.service (:8102) and Pingora cart-gateway.service (:8101) on $INSTANCE..."
gcloud compute ssh "$INSTANCE" --project="$PROJECT" --zone="$ZONE" "${SSH_FLAGS[@]}" --quiet --command="
  set -euo pipefail
  id -u gatediff >/dev/null 2>&1 || sudo useradd --system --no-create-home --shell /usr/sbin/nologin gatediff
  sudo mkdir -p /opt/gatediff /var/lib/gatediff/cartridges /etc/gatediff
  sudo tar -xzf /tmp/gatediff-release.tar.gz -C /opt/gatediff
  sudo rm -f /tmp/gatediff-release.tar.gz
  sudo chmod 755 /opt/gatediff/gatediff-server /opt/gatediff/cart /opt/gatediff/cart-engine /opt/gatediff/cart-gateway
  sudo ln -sf /opt/gatediff/cart /usr/local/bin/cart
  sudo ln -sf /opt/gatediff/cart-engine /usr/local/bin/cart-engine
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
    'PORT=8102',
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
  else
    sudo sed -i 's/^PORT=8101$/PORT=8102/' /etc/gatediff/gatediff.env
  fi

  if [ ! -f /etc/gatediff/cart_ed25519.key ]; then
    PUB_HEX=\$(sudo /opt/gatediff/cart keygen --out-priv /etc/gatediff/cart_ed25519.key)
    sudo chown root:gatediff /etc/gatediff/cart_ed25519.key
    sudo chmod 600 /etc/gatediff/cart_ed25519.key
    echo \"Generated new Ed25519 signing keypair (public_key_hex=\${PUB_HEX})\"
  fi

  if [ -f /opt/gatediff/seed_base.cart ]; then
    sudo /opt/gatediff/cart sign-repack \
      --input /opt/gatediff/seed_base.cart \
      --privkey-file /etc/gatediff/cart_ed25519.key \
      --out-dir /var/lib/gatediff/cartridges \
      --set-version 0.1.0
    sudo rm -f /opt/gatediff/seed_base.cart
    sudo chown -R gatediff:gatediff /var/lib/gatediff/cartridges
  fi

  sudo tee /etc/systemd/system/gatediff.service >/dev/null <<'EOF'
[Unit]
Description=GateDiff Registry & Deterministic PR Security Auditor (Go Static Binary)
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

  sudo tee /etc/systemd/system/cart-gateway.service >/dev/null <<'EOF'
[Unit]
Description=Laplace Pingora Edge Gateway & Zero-Egress .cart Streaming Server (Rust Static Binary)
After=network.target gatediff.service
Wants=gatediff.service

[Service]
Type=simple
User=gatediff
Group=gatediff
WorkingDirectory=/opt/gatediff
Environment=CART_LISTEN_ADDR=127.0.0.1:8101
Environment=CART_UPSTREAM_ADDR=127.0.0.1:8102
Environment=CART_DIR=/var/lib/gatediff/cartridges
Environment=CART_STREAM_CHUNK_BYTES=65536
ExecStart=/opt/gatediff/cart-gateway
Restart=always
RestartSec=2
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ReadOnlyPaths=/var/lib/gatediff/cartridges

[Install]
WantedBy=multi-user.target
EOF

  sudo systemctl daemon-reload
  sudo systemctl enable gatediff cart-gateway >/dev/null 2>&1 || true
  sudo systemctl restart gatediff
  sleep 1
  sudo systemctl restart cart-gateway
  sleep 1
  echo '--- upstream :8102/healthz ---'
  curl -fsS http://127.0.0.1:8102/healthz
  echo ''
  echo '--- pingora :8101/healthz (proxied) ---'
  curl -fsS http://127.0.0.1:8101/healthz
  echo ''
  echo '--- pingora :8101/v1/cartridges/health ---'
  curl -fsS http://127.0.0.1:8101/v1/cartridges/health
  echo ''
"
echo "GateDiff + Pingora cart-gateway redeploy complete!"
