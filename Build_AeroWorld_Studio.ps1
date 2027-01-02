# Rebuild from the local checkout. No package installs or network access.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path -LiteralPath $compiler -PathType Leaf)) {
    throw "请安装 64 位 .NET Framework，缺少 $compiler"
}
function Find-StudioPython {
    $paths = @((Join-Path $PSScriptRoot '.venv\Scripts\python.exe'))
    if ($env:AEROWORLD_PYTHON) { $paths += $env:AEROWORLD_PYTHON }
    if ($env:VIRTUAL_ENV) { $paths += Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe' }
    $paths += @(Get-Command python.exe -CommandType Application -All -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty Source)
    foreach ($candidate in $paths) {
        if (-not [IO.Path]::IsPathRooted($candidate) -or $candidate -like '*\Microsoft\WindowsApps\*') { continue }
        $folder = Split-Path -Parent $candidate
        $console = Join-Path $folder 'python.exe'
        if (-not (Test-Path -LiteralPath $console -PathType Leaf) -or
            -not (Test-Path -LiteralPath (Join-Path $folder 'pythonw.exe') -PathType Leaf)) { continue }
        & $console -B -c "import sys, tkinter, PIL; sys.exit(sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32)"
        if ($LASTEXITCODE -eq 0) { return $console }
    }
    throw '请创建项目 .venv，或激活 Python 3.12 x64 环境，或将 AEROWORLD_PYTHON 设为含 Tk 与 Pillow 的 python.exe 绝对路径。'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Find-StudioPython
    & $python -B -m desktop_app.build_icon
    if ($LASTEXITCODE -ne 0) { throw '无法生成图标。' }
    & $compiler /nologo /optimize+ /target:winexe /platform:x64 /win32icon:desktop_app\assets\aeroworld.ico /win32manifest:desktop_app\launcher\app.manifest /out:AeroWorld_Studio.exe desktop_app\launcher\AeroWorldStudioLauncher.cs
    if ($LASTEXITCODE -ne 0) { throw '编译失败。请关闭运行中的 Studio 后重试。' }
    Write-Output (Join-Path $PSScriptRoot 'AeroWorld_Studio.exe')
} finally {
    Pop-Location
}
