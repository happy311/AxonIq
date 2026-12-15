#!/usr/bin/env bash
# AxonIQ — runs ON the EC2 instance (as root, started by the GitHub Actions workflow through AWS SSM).
#
#   remote_deploy.sh <image-ref> <aws-region>
#   e.g. remote_deploy.sh 123456789012.dkr.ecr.ap-south-1.amazonaws.com/axoniq-api:3f2a9c1 ap-south-1
#
# What it does:  ECR login → pull the new image → `compose up -d` → wait for the container's health check
# → on failure, put the previous image back. Secrets (.env) and model checkpoints live ONLY on this
# server; the pipeline never sees them. Named volumes (DB, Chroma, scans, backups, TLS certs) are never touched.
set -euo pipefail

IMAGE="${1:?usage: remote_deploy.sh <image-ref> <aws-region>}"
REGION="${2:?usage: remote_deploy.sh <image-ref> <aws-region>}"
APP_DIR="${APP_DIR:-/opt/axoniq}"
HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-600}"

cd "$APP_DIR"

# ── Preconditions (fail early, with a message that says what to fix) ──────────────────────────
[ -f docker-compose.yml ] || { echo "ERROR: $APP_DIR/docker-compose.yml missing"; exit 1; }
[ -f .env ]               || { echo "ERROR: $APP_DIR/.env missing — create it from .env.example (see README_DEPLOY_GITHUB_ACTIONS.md §4)"; exit 1; }
ls checkpoints/*.pt >/dev/null 2>&1 \
                          || { echo "ERROR: no checkpoints/*.pt in $APP_DIR — copy your 3 trained checkpoints + SHA256SUMS (README_DEPLOY_AWS.md §5)"; exit 1; }
command -v docker >/dev/null || { echo "ERROR: docker is not installed"; exit 1; }
command -v aws    >/dev/null || { echo "ERROR: aws cli is not installed"; exit 1; }

# `.env` feeds both interpolation (DOMAIN, ACME_EMAIL) and the container; `.deploy.env` pins the image.
dc() { docker compose --env-file .env --env-file .deploy.env "$@"; }

PREV=""
if [ -f .deploy.env ]; then
  PREV="$(grep -E '^AXONIQ_IMAGE=' .deploy.env | tail -n1 | cut -d= -f2- || true)"
fi
echo "previous image: ${PREV:-<none>}"
echo "new image:      $IMAGE"

# ── Pull ──────────────────────────────────────────────────────────────────────────────────────
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${IMAGE%%/*}" >/dev/null
printf 'AXONIQ_IMAGE=%s\n' "$IMAGE" > .deploy.env
chmod 600 .deploy.env
dc pull api

# ── Roll out ──────────────────────────────────────────────────────────────────────────────────
dc up -d --no-build --remove-orphans

wait_healthy() {
  local cid status waited=0
  cid="$(dc ps -q api)"
  [ -n "$cid" ] || { echo "api container not found"; return 1; }
  while [ "$waited" -lt "$HEALTH_TIMEOUT_S" ]; do
    status="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$cid" 2>/dev/null || echo gone)"
    case "$status" in
      healthy)   echo "api is healthy after ${waited}s"; return 0 ;;
      unhealthy) echo "api reported UNHEALTHY"; return 1 ;;
      gone)      echo "api container exited"; return 1 ;;
    esac
    sleep 10; waited=$((waited + 10))
  done
  echo "api not healthy within ${HEALTH_TIMEOUT_S}s"
  return 1
}

if wait_healthy; then
  dc ps
  # Free disk: unused images older than a week (the previous image is newer than that, so rollback stays possible).
  docker image prune -af --filter "until=168h" >/dev/null 2>&1 || true
  echo "DEPLOY OK: $IMAGE"
  exit 0
fi

# ── Failure: show why, then restore the previous version ─────────────────────────────────────
echo "---- last api log lines ----"
dc logs --tail=80 api 2>&1 || true
echo "----------------------------"
if [ -n "$PREV" ] && [ "$PREV" != "$IMAGE" ]; then
  echo "Rolling back to $PREV"
  printf 'AXONIQ_IMAGE=%s\n' "$PREV" > .deploy.env
  dc up -d --no-build --remove-orphans || true
  echo "ROLLED BACK to $PREV"
else
  echo "No previous image to roll back to."
fi
exit 1
