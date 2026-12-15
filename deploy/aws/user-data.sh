#!/usr/bin/env bash
set -euo pipefail
exec > /var/log/bitdb-bootstrap.log 2>&1

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y docker.io docker-compose-v2 git curl

systemctl enable --now docker

mkdir -p /mnt/bitdb_ebs
chmod 755 /mnt/bitdb_ebs

TOKEN=$(curl -s -X PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 21600")
PUB_IP=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/public-ipv4)
export BITDB_DOMAIN="${PUB_IP//./-}.sslip.io"
echo "[bitdb-bootstrap] Public IP: $PUB_IP -> HTTPS Domain: https://$BITDB_DOMAIN"

mkdir -p /opt/bitdb
if [ ! -d /opt/bitdb/.git ]; then
  git clone https://github.com/sRiSh-JaNa-tech/BITDb.git /opt/bitdb
else
  git -C /opt/bitdb pull --ff-only
fi

cd /opt/bitdb/deploy/aws
docker compose -f docker-compose.aws.yml up -d --build
echo "[bitdb-bootstrap] BitDB server + Caddy TLS started on https://$BITDB_DOMAIN"
