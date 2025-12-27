#!/bin/bash

set -e

echo "[git-install] Updating apt metadata..."
apt-get update -y

echo "[git-install] Installing git..."
DEBIAN_FRONTEND=noninteractive apt-get install -y git

echo "[git-install] git installation complete."
