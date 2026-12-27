# 流韵输入法 · FluxIME v9.0-Qwen4L 一键整合安装脚本（内置官方小狼毫 0.17.4 稳定版 + 万象词库 + 流韵桥接 + 桌面快捷方式）
param(
    [switch]$SkipWeaselInstall,
    [switch]$NoLaunch
)

$ErrorActionPreference = "Stop"
$BridgeDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$AppRoot = Split-Path -Parent $BridgeDir

function Get-RimeUserDir {
    try {
        $reg = Get-ItemProperty -Path "HKCU:\Software\Rime\Weasel" -ErrorAction SilentlyContinue
        if ($reg -and $reg.RimeUserDir -and $reg.RimeUserDir.Trim() -ne "") {
            return $reg.RimeUserDir.Trim()
        }
    } catch {}
    return (Join-Path $env:APPDATA "Rime")
}

$RimeUserDir = Get-RimeUserDir

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   流韵输入法 · FluxIME v9.0-Qwen4L 一键安装与原生壳部署" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

function Find-WeaselDeployer {
    # 1. Check official Weasel Registry keys first (handles custom install drives like D:\Rime)
    foreach ($regKey in @(
        "HKLM:\SOFTWARE\WOW6432Node\Rime\Weasel",
        "HKLM:\SOFTWARE\Rime\Weasel",
        "HKCU:\SOFTWARE\Rime\Weasel"
    )) {
        if (Test-Path $regKey) {
            try {
                $root = (Get-ItemProperty -Path $regKey -ErrorAction SilentlyContinue).WeaselRoot
                if ($root -and (Test-Path (Join-Path $root "WeaselDeployer.exe"))) {
                    return (Join-Path $root "WeaselDeployer.exe")
                }
            } catch {}
        }
    }
    # 2. Fallback scan standard Program Files directories
    foreach ($wd in @("C:\Program Files (x86)\Rime", "C:\Program Files\Rime")) {
        if (Test-Path $wd) {
            $f = Get-ChildItem -Path $wd -Recurse -Filter "WeaselDeployer.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($f) { return $f.FullName }
        }
    }
    return $null
}

# 1. Check / Install bundled official Weasel stable release (single clean launch, NO double-launch!)
$Deployer = Find-WeaselDeployer
if (-not $Deployer -and -not $SkipWeaselInstall) {
    $BundledInstaller = Get-ChildItem -Path (Join-Path $AppRoot "weasel_installer") -Filter "weasel-*.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($BundledInstaller -and $BundledInstaller.Length -gt 5000000) {
        Write-Host ""
        Write-Host "[1/5] 即将启动官方稳定版小狼毫安装向导 ($($BundledInstaller.Name))：" -ForegroundColor Green
        Write-Host "      ★ 重要提示：小狼毫安装向导里只会显示官方自带方案，看不到「流韵混输」是正常的！" -ForegroundColor Yellow
        Write-Host "      ★ 请直接一路点「我接受」→「安装」→「完成」（无需勾选任何官方方案）；" -ForegroundColor Yellow
        Write-Host "      ★ 安装完如果弹出「输入法设定」，直接点关闭即可，下一步本脚本会自动部署「流韵混输」！`n" -ForegroundColor Yellow
        $proc = Start-Process -FilePath $BundledInstaller.FullName -PassThru
        if ($proc) { $proc.WaitForExit() }
        Start-Sleep -Seconds 2
        $RimeUserDir = Get-RimeUserDir
        $Deployer = Find-WeaselDeployer
        if ($Deployer) {
            Write-Host "      小狼毫外壳安装成功: $Deployer" -ForegroundColor Green
        } else {
            Write-Host "      [!] 未检测到小狼毫安装目录（可能已取消安装）。脚本将继续预置流韵方案并启动悬浮引擎。" -ForegroundColor Yellow
        }
    } else {
        Write-Host "[!] 未找到内置小狼毫安装包，请手动下载安装官方小狼毫：" -ForegroundColor Yellow
        Write-Host "    https://github.com/rime/weasel/releases/latest" -ForegroundColor White
    }
} elseif ($Deployer) {
    Write-Host "[1/5] 已检测到本机小狼毫 ($Deployer)，跳过重复安装。" -ForegroundColor Green
}

# 2. Deploy FluxIME schema, Lua bridge, dark skin (AFTER Weasel install so default.custom.yaml is never overwritten!)
Write-Host "[2/5] 正在部署 流韵 FluxIME Lua 桥接、方案配置与暗夜青皮肤..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $RimeUserDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $RimeUserDir "lua") | Out-Null

$Ts = Get-Date -Format "yyyyMMdd_HHmmss"
foreach ($fn in @("rime.lua", "default.custom.yaml", "weasel.custom.yaml")) {
    $dst = Join-Path $RimeUserDir $fn
    if (Test-Path $dst) {
        Copy-Item $dst "$dst.bak_$Ts" -Force
    }
}

Copy-Item (Join-Path $BridgeDir "lua\noswitch_ai.lua") (Join-Path $RimeUserDir "lua\noswitch_ai.lua") -Force
Copy-Item (Join-Path $BridgeDir "noswitch_ai.schema.yaml") (Join-Path $RimeUserDir "noswitch_ai.schema.yaml") -Force
Copy-Item (Join-Path $BridgeDir "default.custom.yaml") (Join-Path $RimeUserDir "default.custom.yaml") -Force
Copy-Item (Join-Path $BridgeDir "weasel.custom.yaml") (Join-Path $RimeUserDir "weasel.custom.yaml") -Force

$DstRimeLua = Join-Path $RimeUserDir "rime.lua"
if (Test-Path $DstRimeLua) {
    $cur = Get-Content $DstRimeLua -Raw -Encoding UTF8
    if ($cur -notmatch "noswitch_ai_filter") {
        Add-Content -Path $DstRimeLua -Value ("`n" + (Get-Content (Join-Path $BridgeDir "rime.lua") -Raw -Encoding UTF8)) -Encoding UTF8
    }
} else {
    Copy-Item (Join-Path $BridgeDir "rime.lua") $DstRimeLua -Force
}

# 3. Sync Wanxiang dictionary + 384MB billion-char .gram
Write-Host "[3/5] 正在同步万象 157 万词库与百亿字 .gram 模型..." -ForegroundColor Cyan
$WxWsCandidates = @(
    (Join-Path $AppRoot "rime_pack\wanxiang_ws"),
    (Join-Path $AppRoot "raw_cache\rime_lmdg\wanxiang_ws")
)
$WxWs = $WxWsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($WxWs) {
    foreach ($pat in @("wanxiang.dict.yaml", "wanxiang-lts-zh-hans.gram")) {
        $f = Join-Path $WxWs $pat
        if (Test-Path $f) { Copy-Item $f (Join-Path $RimeUserDir $pat) -Force }
    }
    if (Test-Path (Join-Path $WxWs "dicts")) {
        Copy-Item (Join-Path $WxWs "dicts") (Join-Path $RimeUserDir "dicts") -Recurse -Force
    }
}

# 4. Trigger Weasel re-deploy so 流韵混输 (FluxIME) compiles & activates immediately
if ($Deployer) {
    Write-Host "[4/5] 正在触发小狼毫重新部署「流韵混输 (FluxIME)」方案（约 3~10 秒）..." -ForegroundColor Cyan
    Start-Process -FilePath $Deployer -ArgumentList "/deploy" -Wait
} else {
    Write-Host "[4/5] 方案已预置至 $RimeUserDir，安装小狼毫后重新部署即可生效。" -ForegroundColor Yellow
}

# 5. Create Desktop shortcut & launch FluxIME.exe
$ExePath = Join-Path $AppRoot "FluxIME.exe"
if (Test-Path $ExePath) {
    Write-Host "[5/5] 正在创建桌面快捷方式「流韵输入法 FluxIME」..." -ForegroundColor Cyan
    try {
        $Desk = [Environment]::GetFolderPath("Desktop")
        $Wsh = New-Object -ComObject WScript.Shell
        $Sc = $Wsh.CreateShortcut((Join-Path $Desk "流韵输入法 FluxIME.lnk"))
        $Sc.TargetPath = $ExePath
        $Sc.WorkingDirectory = $AppRoot
        $Sc.Description = "流韵输入法 FluxIME v9.0 (纯CPU零显存免切换中英混输)"
        $Sc.Save()
    } catch {}
    if (-not $NoLaunch) {
        Write-Host "      正在启动 FluxIME.exe（最小化或点×将隐藏到任务栏右下角系统托盘）..." -ForegroundColor Green
        Start-Process -FilePath $ExePath -WorkingDirectory $AppRoot
    }
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  ✅ 安装完成！使用方式：" -ForegroundColor Green
Write-Host "  1. 日常办公/微信/浏览器：按 Win+Space 切换到「小狼毫 · 流韵混输」" -ForegroundColor White
Write-Host "  2. 进无边框游戏聊天：按 Ctrl+Alt+G 一键切游戏无注入模式（防误弹、T不入拼音）" -ForegroundColor White
Write-Host "  3. 后台引擎已运行，点 × 或最小化会隐藏到任务栏右下角系统托盘，单击恢复、右键菜单！" -ForegroundColor White
Write-Host "============================================================" -ForegroundColor Green
