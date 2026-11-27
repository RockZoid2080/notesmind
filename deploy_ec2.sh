#!/usr/bin/env bash
set -e

echo "=================================================="
echo "🚀 NotesMind EC2 Automated Deployment Script"
echo "=================================================="

# 1. System Updates
echo "📦 Updating system packages..."
sudo apt-get update -y
sudo apt-get upgrade -y
sudo apt-get install -y ca-certificates curl gnupg lsb-release git

# 2. Setup 2GB Swap (Prevents Out-Of-Memory on t3/t2 instances)
if [ ! -f /swapfile ]; then
    echo "💾 Creating 2GB Swapfile for memory headroom..."
    sudo fallocate -l 2G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile
    sudo swapon /swapfile
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
    echo "✅ Swapfile enabled."
else
    echo "✅ Swapfile already exists."
fi

# 3. Install Official Docker & Docker Compose Plugin
if ! command -v docker &> /dev/null; then
    echo "🐳 Installing Docker Engine & Compose..."
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg

    echo \
      "deb [arch="$(dpkg --print-architecture)" signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
      "$(. /etc/os-release && echo "$VERSION_CODENAME")" stable" | \
      sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

    sudo apt-get update -y
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
    sudo usermod -aG docker "$USER"
    sudo systemctl enable docker
    sudo systemctl start docker
    echo "✅ Docker installed successfully."
else
    echo "✅ Docker is already installed."
fi

# 4. Check for .env file and validate API key
if [ ! -f .env ]; then
    echo "⚠️  No .env file found! Copying from .env.example..."
    cp .env.example .env
    echo "👉 Please edit .env with your OPENAI_API_KEY before running:"
    echo "   nano .env"
    exit 1
fi

if grep -q "your_openrouter_api_key_here" .env || grep -q "your_openai_or_openrouter_api_key_here" .env; then
    echo "❌ OPENAI_API_KEY is still set to placeholder in .env. Please update it first."
    exit 1
fi

# 5. Build and Launch Container
echo "🔨 Building & Starting NotesMind Container..."
sudo docker compose up -d --build

# 6. Health Verification Loop
echo "⏳ Waiting for NotesMind to become healthy..."
MAX_ATTEMPTS=12
for i in $(seq 1 $MAX_ATTEMPTS); do
    if curl -sf http://localhost:8501/_stcore/health > /dev/null 2>&1; then
        echo "✅ NotesMind is healthy and responding!"
        break
    fi
    if [ "$i" -eq "$MAX_ATTEMPTS" ]; then
        echo "❌ Health check failed after 2 minutes. Checking container logs:"
        sudo docker compose logs --tail=50
        exit 1
    fi
    echo "  Attempt $i/$MAX_ATTEMPTS — waiting 10s..."
    sleep 10
done

echo "=================================================="
echo "🎉 NotesMind is successfully deployed and running!"
echo "Access your app at: http://<EC2-PUBLIC-IP>:8501"
echo "View logs with: sudo docker compose logs -f"
echo "=================================================="
