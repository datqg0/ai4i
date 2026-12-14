param(
    [Parameter(Mandatory = $true)]
    [string]$DockerUser,
    [string]$Repo = "ai4i26-rag",
    [string]$Tag = "v1.0.0",
    [string]$Dockerfile = "Dockerfile.gguf"
)

$ErrorActionPreference = "Stop"
$Image = "$DockerUser/${Repo}:$Tag"

Write-Host "1. Checking Docker daemon..."
docker info | Out-Null

Write-Host "2. Building $Image from $Dockerfile..."
docker build -f $Dockerfile -t $Image .

Write-Host "3. Logging in & pushing $Image to Docker Hub..."
docker login
docker push $Image
docker buildx imagetools inspect $Image

Write-Host "4. Updating docker-compose.yml image reference..."
$compose = Get-Content docker-compose.yml -Raw -Encoding UTF8
$updated = $compose -replace "DOCKERHUB_USERNAME/ai4i26-rag:v1\.0\.0", $Image
Set-Content docker-compose.yml $updated -Encoding UTF8 -NoNewline

Write-Host "5. Testing pull + compose up + smoke test..."
docker compose config
docker compose pull
docker compose up -d --no-build
Start-Sleep -Seconds 25
.\work\.venv-rag\Scripts\python.exe scripts\smoke_test.py --url http://127.0.0.1:8000
docker compose down
Write-Host "DONE! Published $Image and verified Docker Compose smoke test."
