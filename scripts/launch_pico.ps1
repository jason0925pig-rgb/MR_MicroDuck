param(
    [int]$Port = 5173,
    [switch]$Dev,
    [string]$Page = "microduck.html"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Workspace = Split-Path -Parent $Root
$WebDir = Join-Path $Root "web"

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "npm not found. Install Node.js 20+ and reopen the terminal."
}

$AdbCandidates = @(
    (if ($env:ANDROID_HOME) { Join-Path $env:ANDROID_HOME "platform-tools\adb.exe" }),
    (if ($env:ANDROID_SDK_ROOT) { Join-Path $env:ANDROID_SDK_ROOT "platform-tools\adb.exe" }),
    (Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"),
    (Join-Path $Workspace "_toolchain\Android\Sdk\platform-tools\adb.exe"),
    (Get-Command adb -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique
$Adb = $AdbCandidates | Select-Object -First 1

if (-not $Adb) {
    throw "adb.exe not found. Install Android platform-tools and add adb to PATH, or set ANDROID_HOME."
}

if (-not (Test-Path (Join-Path $WebDir "node_modules"))) {
    Write-Host "[setup] Installing web dependencies..."
    Push-Location $WebDir
    try { npm install } finally { Pop-Location }
}

if (-not $Dev -and -not (Test-Path (Join-Path $WebDir "dist"))) {
    Write-Host "[setup] Building web bundle..."
    Push-Location $WebDir
    try { npm run build } finally { Pop-Location }
}

Write-Host "[1/3] Checking PICO 4 Ultra ADB connection..."
& $Adb wait-for-device
& $Adb reverse "tcp:$Port" "tcp:$Port"
Write-Host "[OK] adb reverse tcp:$Port -> tcp:$Port ready."

Write-Host "[2/3] Starting local web server on port $Port..."
$modeCmd = if ($Dev) { "npm run dev -- --port $Port" } else { "npm run preview -- --port $Port" }
$serverProc = Start-Process -FilePath "powershell.exe" `
    -ArgumentList "-NoExit", "-Command", "Set-Location '$WebDir'; $modeCmd" `
    -PassThru

Start-Sleep -Seconds 2

Write-Host "[3/3] Launching PICO Browser on headset..."
$url = "http://localhost:$Port"
if ($Page) {
    $cleanPage = $Page.TrimStart("/")
    $url = "$url/$cleanPage"
}
& $Adb shell am start -a android.intent.action.VIEW -d $url

Write-Host ""
Write-Host "Ready! Put on your PICO 4 Ultra and tap '进入 PICO 4 Ultra MR 空间'."
Write-Host "Web server PID: $($serverProc.Id) (close that PowerShell window to stop the server)."