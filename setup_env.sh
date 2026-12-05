#!/usr/bin/env bash
# One-shot infrastructure for a fresh Ubuntu 24.04 GPU box: Docker + nvidia-container-toolkit + texlive.
# (registry mirrors below are China-optimized; swap for your region if needed.)
set -x
export DEBIAN_FRONTEND=noninteractive

echo "=== [1/6] apt update + base deps ==="
apt-get update -y
apt-get install -y ca-certificates curl gnupg git python3-pip python3-venv

echo "=== [2/6] add docker-ce (Aliyun mirror) + nvidia-toolkit repos ==="
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://mirrors.aliyun.com/docker-ce/linux/ubuntu/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://mirrors.aliyun.com/docker-ce/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" > /etc/apt/sources.list.d/docker.list

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' > /etc/apt/sources.list.d/nvidia-container-toolkit.list

echo "=== [3/6] install docker-ce + nvidia-container-toolkit ==="
apt-get update -y
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin nvidia-container-toolkit

echo "=== [4/6] configure docker (registry mirror + nvidia runtime) ==="
mkdir -p /etc/docker
cat > /etc/docker/daemon.json <<'EOF'
{
  "registry-mirrors": [
    "https://docker.m.daocloud.io",
    "https://docker.1ms.run"
  ]
}
EOF
nvidia-ctk runtime configure --runtime=docker
systemctl enable docker
systemctl restart docker

echo "=== [5/6] install texlive (LaTeX compile) ==="
apt-get install -y texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra

echo "=== [6/6] verify ==="
docker --version
docker info 2>/dev/null | grep -iE "Runtimes|Server Version" | head -5
which pdflatex && pdflatex --version | head -1
which bibtex
echo "=== SETUP_ALL_DONE ==="
