#!/usr/bin/env bash
# AWS EC2 User-Data bootstrap for BitDB (Ubuntu 24.04 LTS on t3.medium / c6i.large)
# Sized for a 2 GB BitDB database on a 30 GB gp3 EBS volume (3,000 IOPS, 250 MB/s).
set -euo pipefail

apt-get update -y
apt-get install -y docker.io docker-compose-plugin git curl

systemctl enable --now docker

# Prepare data mount directory for the 2 GB BitDB database
mkdir -p /mnt/bitdb_ebs
chmod 755 /mnt/bitdb_ebs

# Clone repository and start BitDB + Caddy TLS reverse proxy
mkdir -p /opt/bitdb
if [ ! -d /opt/bitdb/.git ]; then
  git clone https://github.com/sRiSh-JaNa-tech/BITDb.git /opt/bitdb
fi

cd /opt/bitdb/deploy/aws
# Set BITDB_DOMAIN to your DNS A-record pointing at this EC2 Elastic IP
export BITDB_DOMAIN="${BITDB_DOMAIN:-api.getbitdb.org}"
docker compose -f docker-compose.aws.yml up -d --build
