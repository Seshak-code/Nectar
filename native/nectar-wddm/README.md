# nectar-wddm: a borrowed GPU among the computer's own

`nectar_mcdm.sys` is a compute-only WDDM driver (MCDM, the Microsoft Compute Driver Model) for a device that stands for a borrowed GPU. It's option B of [docs/driver/wddm-render-driver.md](../../docs/driver/wddm-render-driver.md): a **presence driver**, the smallest kernel driver that could get the GPU listed in Task Manager.

## What it does, and doesn't

- **Reports:** one engine, "Compute", and one memory segment as large as the borrowed GPU's memory. The borrower service writes that size into the device's registry key, as `DedicatedMemoryMB`, before it starts the device. The default is 8192.
- **Runs nothing.** Programs still reach the borrowed GPU through Nectar's Vulkan and CUDA drivers. Work sent to this device finishes as soon as it arrives, and it refuses allocations.
- **How finished work is reported:** as a GPU's interrupt would, through `DxgkCbSynchronizeExecution` and `DxgkCbNotifyInterrupt`, then the scheduler's DPC. By default that happens from the driver's own DPC once `SubmitCommand` has returned, as it would with hardware; `CompletionMode` 0 in the device's registry key reports it inside `SubmitCommand` instead. Both are there so that one VM session can try each.
- **Status escape:** `D3DKMTEscape` with `nectar_escape.h`'s status command answers what the driver has seen: command buffers rendered, DMA buffers sent and reported finished, preemptions, the last fences, and how often `DxgkCbSynchronizeExecution` failed, with its last status.
- **Doesn't let Direct3D games run without vkd3d-proton or DXVK beside them.** That needs a render driver, which is far larger, and Direct3D 12 has no open user-mode driver to start from.
- **Usage figures:** Task Manager measures engines from the work the scheduler sees, so this one will show 0% while the borrowed GPU is busy. Showing the lender's figures is an open question: the optional `DXGK_ADAPTER_PERFDATA` query carries temperature, fan and power, but not usage.

## How it's built

- **The MCDM kind:** a "prototype" device, with no GPU MMU and no IOMMU, which Windows 10 2004 and later accept for one process at a time. So it has the physical-addressing callbacks (`Patch`, `Render`, `SubmitCommand`).
- **Callbacks:** every one Microsoft's MCDM implementation guidelines require, and none they prohibit (VidPN, overlays, `Present`, `NotifyAcpiEvent`).
- **Caps:** `ComputeOnly`, `WDDMVersion` 2.6, per-engine reset, and preemption at DMA buffer boundaries, as those guidelines ask.
- **INF:** class `ComputeAccelerator` (`{F01A9D53-3FF6-48D2-9F97-C8A7004BE10C}`), for a root-enumerated device `Root\NectarCompute`.
- **Sources:** written from the WDK's headers and Microsoft's documentation. No one else's code.

## Building

```powershell
.\build.ps1
```

It builds `mcdm_probe.exe` too, the program that checks the driver in the VM (below).

It needs a Windows Driver Kit of the same version as an installed SDK, and uses the newest such pair. Mixed versions clash: WDK 10.0.22621's display headers beside SDK 10.0.26100's define `_DXGK_FEATURE_ID` twice. It builds with WDK and SDK 10.0.26100 at warning level 4, warnings as errors, and the INF passes `infverif /w`. Output goes to `build\nectar-wddm`.

## Trying it: only in a test-signed virtual machine

A driver in development is test-signed, which needs test signing on and Secure Boot off. That's never done on the computer you use: Riot Vanguard, for one, won't run with test signing on. So it's tried in a Hyper-V virtual machine:

1. **A Windows 11 VM, Generation 2, with Secure Boot off** in its settings. It has no GPU of its own, so it borrows the host's over Hyper-V's network, as a laptop would over Wi‑Fi.
2. **In the VM, as administrator:** `bcdedit /set testsigning on`, then restart it.
3. **Signing:** a self-signed test certificate signs the catalog, and the VM trusts that certificate.
4. **Installing, in the VM:** `devgen /add /hardwareid Root\NectarCompute`, then `pnputil /add-driver nectar_mcdm.inf /install`.
5. **Checking it:** `mcdm_probe.exe`. It finds the device by its hardware ID, so nothing of Nectar's is sent to another driver, then answers what a program can of the questions below: whether the adapter opens, what type, engines and memory Windows reports for it, and whether 100 command buffers sent through `D3DKMTRender` each come back finished, with the driver's own counts before and after. It prints PASS or FAIL. To try the other way of reporting finished work, set `CompletionMode` to 0 in the device's key, restart the device, and run it again.

## What the first runs have to answer

1. **Does Windows start a WDDM miniport on a root-enumerated device with no hardware behind it?** Microsoft's documentation doesn't say. Its own Basic Render Driver is root-enumerated, but it's Microsoft's: on the dev laptop it's `ROOT\BasicRender\0000`, an adapter with 13 engines and 2 memory segments, and `mcdm_probe -signal-only ROOT\BasicRender` gets notifications through a context on it, which checks the probe's own scheduler calls.
2. **Does `DxgkCbSynchronizeExecution` work with no interrupt connected?** This driver uses it to report finished work, as a GPU's interrupt would.
3. **Does Task Manager list the device,** with its engine and memory?
4. **Do DirectX programs leave it alone?** Compute-only devices are meant to be enumerated through DXCore, not DXGI.

If 2 fails both ways, `DxgkCbSynchronizeExecution` can't stand in for an interrupt on this device, and the next step is a different kind of device; if 1 fails, a different kind of device too.
