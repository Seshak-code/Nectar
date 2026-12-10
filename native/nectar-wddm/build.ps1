# Builds nectar_mcdm.sys with the WDK's compiler setup, without Visual Studio's driver projects, and checks
# its INF. Output goes to build\nectar-wddm. Signing is a separate step, done only for a test-signed VM.
param([string] $Output = (Join-Path $PSScriptRoot "..\..\build\nectar-wddm"))
$ErrorActionPreference = "Stop"
$kits = "${env:ProgramFiles(x86)}\Windows Kits\10"
# The newest kit with both the WDK's kernel headers and the SDK's shared ones, all of one version: the WDK's
# display headers and the SDK's clash when they're from different kits (_DXGK_FEATURE_ID twice, for one)
$wdk = Get-ChildItem "$kits\Include" -Directory | Where-Object { (Test-Path "$($_.FullName)\km\dispmprt.h") -and (Test-Path "$($_.FullName)\shared\d3dukmdt.h") -and (Test-Path "$kits\Lib\$($_.Name)\km\x64\displib.lib") } |
    Sort-Object { [version]$_.Name } | Select-Object -Last 1 -ExpandProperty Name
if (-not $wdk) { throw "no Windows Driver Kit whose kernel headers match an installed SDK's: install the WDK of the SDK's version" }
"building with kit $wdk"
$sdk = $wdk
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vcvars = & $vswhere -latest -products * -find "VC\Auxiliary\Build\vcvars64.bat" | Select-Object -First 1
New-Item -ItemType Directory -Force $Output | Out-Null
$Output = (Resolve-Path $Output).Path

$includes = @("$kits\Include\$wdk\km", "$kits\Include\$sdk\shared") | ForEach-Object { "/I`"$_`"" }
$defines = @(
    "_AMD64_", "AMD64", "_WIN64",
    # Windows 11 22H2 and later; ExAllocatePool2 needs 2004 or later
    "NTDDI_VERSION=0x0A00000C", "_WIN32_WINNT=0x0A00", "WINVER=0x0A00",
    # WDDM 2.6, the first with compute-only drivers
    "DXGKDDI_INTERFACE_VERSION=0xB004"
) | ForEach-Object { "/D$_" }
$compile = "cl /nologo /c /kernel /W4 /WX /O2 /Zi /GS /Gy /Zc:wchar_t- " + ($defines -join " ") + " " + ($includes -join " ") + " /Fo`"$Output\nectar_mcdm.obj`" /Fd`"$Output\nectar_mcdm.compile.pdb`" `"$PSScriptRoot\nectar_mcdm.c`""
$libs = "$kits\Lib\$wdk\km\x64"
$link = "link /nologo /DRIVER /SUBSYSTEM:NATIVE /ENTRY:GsDriverEntry /NODEFAULTLIB /MACHINE:X64 /DEBUG /OPT:REF /OPT:ICF /RELEASE /LIBPATH:`"$libs`" /OUT:`"$Output\nectar_mcdm.sys`" /PDB:`"$Output\nectar_mcdm.pdb`" `"$Output\nectar_mcdm.obj`" ntoskrnl.lib hal.lib displib.lib BufferOverflowFastFailK.lib"
cmd /c "call `"$vcvars`" >nul 2>nul && $compile && $link"
if ($LASTEXITCODE -ne 0) { throw "the build failed" }
Copy-Item "$PSScriptRoot\nectar_mcdm.inf" $Output -Force
$infverif = Get-ChildItem "$kits\Tools\*\x64\infverif.exe" | Sort-Object { [version]$_.Directory.Parent.Name } | Select-Object -Last 1 -ExpandProperty FullName
& $infverif /w "$Output\nectar_mcdm.inf"
if ($LASTEXITCODE -ne 0) { throw "infverif found problems with the INF" }
# The probe that checks the driver from a program, in the VM
$probe = "cl /nologo /EHsc /W4 /WX /O2 /MT /DUNICODE /D_UNICODE /I`"$kits\Include\$sdk\shared`" /Fo`"$Output\mcdm_probe.obj`" /Fe`"$Output\mcdm_probe.exe`" `"$PSScriptRoot\mcdm_probe.cpp`" gdi32.lib cfgmgr32.lib"
cmd /c "call `"$vcvars`" >nul 2>nul && $probe"
if ($LASTEXITCODE -ne 0) { throw "the probe's build failed" }
Get-Item "$Output\nectar_mcdm.sys", "$Output\nectar_mcdm.inf", "$Output\mcdm_probe.exe" | ForEach-Object { "{0,-18} {1,8:N0} bytes" -f $_.Name, $_.Length }
