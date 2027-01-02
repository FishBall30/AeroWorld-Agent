# Use Windows Shell COM directly. No VBS or script-host process is launched.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'AeroWorld_Studio.exe'
$icon = Join-Path $PSScriptRoot 'desktop_app\assets\aeroworld.ico'
if (-not (Test-Path -LiteralPath $target -PathType Leaf) -or
    -not (Test-Path -LiteralPath $icon -PathType Leaf)) {
    & (Join-Path $PSScriptRoot 'Build_AeroWorld_Studio.ps1')
}
$desktop = [Environment]::GetFolderPath('Desktop')
if (-not $desktop -or -not (Test-Path -LiteralPath $desktop -PathType Container)) {
    throw '当前帐户的桌面目录不可用。'
}
$path = Join-Path $desktop 'AeroWorld-Agent Studio.lnk'
$description = 'AeroWorld-Agent 低空智能网联可验证世界模型与预测切片实验平台'
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($path)
$link.TargetPath = $target
$link.WorkingDirectory = $PSScriptRoot
$link.Arguments = ''
$link.WindowStyle = 1
$link.IconLocation = "$icon,0"
$link.Description = $description
$link.Save()
$check = $shell.CreateShortcut($path)
if ($check.TargetPath -ne $target -or $check.WorkingDirectory -ne $PSScriptRoot -or
    $check.Arguments -or ($check.IconLocation -replace ',\s*0$', ',0') -ne "$icon,0" -or
    $check.Description -ne $description) {
    throw "快捷方式回读失败，请检查桌面写入权限和路径 $path 。"
}
$check | Select-Object FullName, TargetPath, WorkingDirectory, IconLocation, Description
