// nectar_mcdm.sys: a compute-only WDDM driver (MCDM) that gives a borrowed GPU a place among the
// computer's own, so that Task Manager lists it beside them. Option B of docs/driver/wddm-render-driver.md.
//
// It's a presence driver: no work runs on it yet. Programs still reach the borrowed GPU through
// Nectar's Vulkan and CUDA drivers, which this doesn't change. It reports:
//  - one engine, "Compute", which finishes whatever is sent to it as soon as it arrives: from its own
//    DPC once SubmitCommand has returned, as hardware would, or inside SubmitCommand if the device's
//    registry key has CompletionMode 0;
//  - one memory segment, as large as the borrowed GPU's memory, which the borrower service writes into
//    the device's registry key as DedicatedMemoryMB before it starts the device.
//
// It's a "prototype" MCDM device: no GPU MMU and no IOMMU, which Windows 10 2004 and later accept, one
// process at a time. So it has the physical-addressing callbacks (Patch, Render, SubmitCommand) and
// none of the virtual-addressing ones. Every callback Microsoft's MCDM guidelines require is here, and
// none of the ones they prohibit (display, VidPN, overlays, Present).
//
// Written from the WDK's headers and Microsoft's documentation (MCDM overview, architecture and
// implementation guidelines); no code of anyone else's. Not yet loaded anywhere: the first thing to learn,
// in a test-signed virtual machine, is whether Windows starts a WDDM miniport on a root-enumerated
// device with no hardware behind it, and whether Task Manager then lists it.

#include <ntddk.h>
#include <ntstrsafe.h>
#include <dispmprt.h>

#include "nectar_escape.h"

#define NECTAR_TAG 'cMtN'
#define DEFAULT_MEMORY_MB 8192
#define DMA_BUFFER_SIZE (64 * 1024)
#define PAGING_BUFFER_SIZE (64 * 1024)

// The adapter
typedef struct NECTAR_ADAPTER {
    PDEVICE_OBJECT Pdo;
    DXGKRNL_INTERFACE Dxgk;
    DXGK_START_INFO StartInfo;
    ULONGLONG MemoryBytes;
    // NECTAR_COMPLETE_AT_ONCE or NECTAR_COMPLETE_FROM_DPC, from the registry
    ULONG CompletionMode;
    // Guards everything below, and keeps notifications in the order the work came
    KSPIN_LOCK Lock;
    // The newest fence sent, and the newest reported finished, which preemption and resets report
    UINT SubmittedFence;
    UINT CompletedFence;
    // A preemption asked for and not yet answered, which waits for the work before it to be reported
    BOOLEAN PreemptPending;
    UINT PreemptFence;
    // Reports finished work after SubmitCommand returns
    KDPC CompletionDpc;
    // For the status escape
    ULONGLONG Submitted;
    ULONGLONG Completed;
    ULONGLONG Preempted;
    volatile LONG64 Rendered;
    ULONGLONG SynchronizeFailures;
    NTSTATUS LastSynchronizeStatus;
} NECTAR_ADAPTER;

typedef struct NECTAR_DEVICE {
    NECTAR_ADAPTER* Adapter;
    HANDLE DxgkDevice;
} NECTAR_DEVICE;

typedef struct NECTAR_CONTEXT {
    NECTAR_DEVICE* Device;
    UINT NodeOrdinal;
    UINT EngineAffinity;
} NECTAR_CONTEXT;

static void* NectarAllocate(SIZE_T size) {
    return ExAllocatePool2(POOL_FLAG_NON_PAGED, size, NECTAR_TAG);
}

// ---- The memory the borrowed GPU has, from the device's registry key ----

// A DWORD from the device's registry key, or `otherwise` if it isn't there
static ULONG NectarReadSetting(NECTAR_ADAPTER* adapter, PCWSTR name, ULONG otherwise) {
    DXGK_DEVICE_INFO info;
    RtlZeroMemory(&info, sizeof(info));
    if (!NT_SUCCESS(adapter->Dxgk.DxgkCbGetDeviceInformation(adapter->Dxgk.DeviceHandle, &info))) {
        return otherwise;
    }
    ULONG value = otherwise;
    RTL_QUERY_REGISTRY_TABLE table[2];
    RtlZeroMemory(table, sizeof(table));
    table[0].Flags = RTL_QUERY_REGISTRY_DIRECT | RTL_QUERY_REGISTRY_TYPECHECK | RTL_QUERY_REGISTRY_REQUIRED;
    table[0].Name = (PWSTR)name;
    table[0].EntryContext = &value;
    table[0].DefaultType = (REG_DWORD << RTL_QUERY_REGISTRY_TYPECHECK_SHIFT) | REG_NONE;
    if (!NT_SUCCESS(RtlQueryRegistryValues(RTL_REGISTRY_ABSOLUTE, info.DeviceRegistryPath.Buffer, table, NULL, NULL))) {
        return otherwise;
    }
    return value;
}

static ULONGLONG NectarReadMemoryBytes(NECTAR_ADAPTER* adapter) {
    ULONG megabytes = NectarReadSetting(adapter, L"DedicatedMemoryMB", DEFAULT_MEMORY_MB);
    if (megabytes == 0) {
        megabytes = DEFAULT_MEMORY_MB;
    }
    return (ULONGLONG)megabytes * 1024 * 1024;
}

// ---- Start and stop ----

static KDEFERRED_ROUTINE NectarCompletionDpc;

static NTSTATUS APIENTRY NectarAddDevice(IN_CONST_PDEVICE_OBJECT pdo, OUT_PPVOID context) {
    NECTAR_ADAPTER* adapter = NectarAllocate(sizeof(NECTAR_ADAPTER));
    if (adapter == NULL) {
        return STATUS_NO_MEMORY;
    }
    // ExAllocatePool2 gives it zeroed
    adapter->Pdo = (PDEVICE_OBJECT)pdo;
    KeInitializeSpinLock(&adapter->Lock);
    KeInitializeDpc(&adapter->CompletionDpc, NectarCompletionDpc, adapter);
    *context = adapter;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarStartDevice(IN_CONST_PVOID context, IN_PDXGK_START_INFO startInfo, IN_PDXGKRNL_INTERFACE dxgk,
                                           OUT_PULONG sources, OUT_PULONG children) {
    NECTAR_ADAPTER* adapter = (NECTAR_ADAPTER*)context;
    adapter->StartInfo = *startInfo;
    adapter->Dxgk = *dxgk;
    adapter->MemoryBytes = NectarReadMemoryBytes(adapter);
    adapter->CompletionMode = NectarReadSetting(adapter, L"CompletionMode", NECTAR_COMPLETE_FROM_DPC) == NECTAR_COMPLETE_AT_ONCE
        ? NECTAR_COMPLETE_AT_ONCE : NECTAR_COMPLETE_FROM_DPC;
    adapter->SubmittedFence = 0;
    adapter->CompletedFence = 0;
    adapter->PreemptPending = FALSE;
    // Nothing to show anything on, and nothing plugged into it
    *sources = 0;
    *children = 0;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarStopDevice(IN_CONST_PVOID context) {
    NECTAR_ADAPTER* adapter = (NECTAR_ADAPTER*)context;
    // No report of finished work may run after this
    KeRemoveQueueDpc(&adapter->CompletionDpc);
    KeFlushQueuedDpcs();
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarRemoveDevice(IN_CONST_PVOID context) {
    ExFreePoolWithTag((PVOID)context, NECTAR_TAG);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarDispatchIoRequest(IN_CONST_PVOID context, IN_ULONG sourceId, IN_PVIDEO_REQUEST_PACKET packet) {
    UNREFERENCED_PARAMETER(context);
    UNREFERENCED_PARAMETER(sourceId);
    UNREFERENCED_PARAMETER(packet);
    return STATUS_NOT_SUPPORTED;
}

static NTSTATUS APIENTRY NectarSetPowerState(IN_CONST_PVOID context, IN_ULONG deviceUid, IN_DEVICE_POWER_STATE state, IN_POWER_ACTION action) {
    UNREFERENCED_PARAMETER(context);
    UNREFERENCED_PARAMETER(deviceUid);
    UNREFERENCED_PARAMETER(state);
    UNREFERENCED_PARAMETER(action);
    return STATUS_SUCCESS;
}

static VOID APIENTRY NectarResetDevice(IN_CONST_PVOID context) {
    UNREFERENCED_PARAMETER(context);
}

static VOID APIENTRY NectarUnload(VOID) {
}

static NTSTATUS APIENTRY NectarQueryInterface(IN_CONST_PVOID context, IN_PQUERY_INTERFACE query) {
    UNREFERENCED_PARAMETER(context);
    UNREFERENCED_PARAMETER(query);
    return STATUS_NOT_SUPPORTED;
}

static VOID APIENTRY NectarControlEtwLogging(IN_BOOLEAN enable, IN_ULONG flags, IN_UCHAR level) {
    UNREFERENCED_PARAMETER(enable);
    UNREFERENCED_PARAMETER(flags);
    UNREFERENCED_PARAMETER(level);
}

// ---- Children: none, as nothing is shown ----

static NTSTATUS APIENTRY NectarQueryChildRelations(IN_CONST_PVOID context, PDXGK_CHILD_DESCRIPTOR relations, ULONG size) {
    UNREFERENCED_PARAMETER(context);
    UNREFERENCED_PARAMETER(relations);
    UNREFERENCED_PARAMETER(size);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarQueryChildStatus(IN_CONST_PVOID context, INOUT_PDXGK_CHILD_STATUS status, IN_BOOLEAN nonDestructiveOnly) {
    UNREFERENCED_PARAMETER(context);
    UNREFERENCED_PARAMETER(status);
    UNREFERENCED_PARAMETER(nonDestructiveOnly);
    return STATUS_INVALID_PARAMETER;
}

static NTSTATUS APIENTRY NectarQueryDeviceDescriptor(IN_CONST_PVOID context, IN_ULONG childUid, INOUT_PDXGK_DEVICE_DESCRIPTOR descriptor) {
    UNREFERENCED_PARAMETER(context);
    UNREFERENCED_PARAMETER(childUid);
    UNREFERENCED_PARAMETER(descriptor);
    return STATUS_MONITOR_NO_MORE_DESCRIPTOR_DATA;
}

// ---- What the adapter is ----

static NTSTATUS NectarDriverCaps(NECTAR_ADAPTER* adapter, DXGK_DRIVERCAPS* caps) {
    UNREFERENCED_PARAMETER(adapter);
    RtlZeroMemory(caps, sizeof(*caps));
    caps->HighestAcceptableAddress.QuadPart = (LONGLONG)-1;
    caps->MaxAllocationListSlotId = 256;
    caps->SchedulingCaps.MultiEngineAware = 1;
    caps->SchedulingCaps.PreemptionAware = 1;
    caps->SchedulingCaps.LowIrqlPreemptCommand = 1;
    caps->GpuEngineTopology.NbAsymetricProcessingNodes = 1;
    caps->WDDMVersion = DXGKDDI_WDDMv2_6;
    caps->PreemptionCaps.GraphicsPreemptionGranularity = D3DKMDT_GRAPHICS_PREEMPTION_DMA_BUFFER_BOUNDARY;
    caps->PreemptionCaps.ComputePreemptionGranularity = D3DKMDT_COMPUTE_PREEMPTION_DMA_BUFFER_BOUNDARY;
    caps->SupportPerEngineTDR = TRUE;
    caps->MiscCaps.ComputeOnly = 1;
    return STATUS_SUCCESS;
}

// One segment, of the borrowed GPU's memory. Only its size means anything: nothing is placed in it yet.
static NTSTATUS NectarSegments(NECTAR_ADAPTER* adapter, DXGK_QUERYSEGMENTOUT4* out, UINT outputSize) {
    if (outputSize < sizeof(*out)) {
        return STATUS_BUFFER_TOO_SMALL;
    }
    if (out->pSegmentDescriptor == NULL) {
        out->NbSegment = 1;
        return STATUS_SUCCESS;
    }
    if (out->NbSegment < 1 || out->SegmentDescriptorStride < sizeof(DXGK_SEGMENTDESCRIPTOR4)) {
        return STATUS_INVALID_PARAMETER;
    }
    DXGK_SEGMENTDESCRIPTOR4* segment = (DXGK_SEGMENTDESCRIPTOR4*)out->pSegmentDescriptor;
    RtlZeroMemory(segment, sizeof(*segment));
    segment->BaseAddress.QuadPart = 0;
    segment->Size = (SIZE_T)adapter->MemoryBytes;
    segment->CommitLimit = (SIZE_T)adapter->MemoryBytes;
    out->NbSegment = 1;
    // Paging buffers in system memory
    out->PagingBufferSegmentId = 0;
    out->PagingBufferSize = PAGING_BUFFER_SIZE;
    out->PagingBufferPrivateDataSize = 0;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarQueryAdapterInfo(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_QUERYADAPTERINFO query) {
    NECTAR_ADAPTER* adapter = (NECTAR_ADAPTER*)handle;
    switch (query->Type) {
    case DXGKQAITYPE_DRIVERCAPS:
        if (query->OutputDataSize < sizeof(DXGK_DRIVERCAPS)) {
            return STATUS_BUFFER_TOO_SMALL;
        }
        return NectarDriverCaps(adapter, (DXGK_DRIVERCAPS*)query->pOutputData);
    case DXGKQAITYPE_NUMPOWERCOMPONENTS:
        if (query->OutputDataSize < sizeof(UINT)) {
            return STATUS_BUFFER_TOO_SMALL;
        }
        *(UINT*)query->pOutputData = 0;
        return STATUS_SUCCESS;
    case DXGKQAITYPE_HISTORYBUFFERPRECISION:
        if (query->OutputDataSize < sizeof(DXGKARG_HISTORYBUFFERPRECISION)) {
            return STATUS_BUFFER_TOO_SMALL;
        }
        ((DXGKARG_HISTORYBUFFERPRECISION*)query->pOutputData)->PrecisionBits = 64;
        return STATUS_SUCCESS;
    case DXGKQAITYPE_QUERYSEGMENT4:
        return NectarSegments(adapter, (DXGK_QUERYSEGMENTOUT4*)query->pOutputData, query->OutputDataSize);
    default:
        return STATUS_NOT_SUPPORTED;
    }
}

static NTSTATUS APIENTRY NectarGetNodeMetadata(IN_CONST_HANDLE handle, UINT nodeOrdinal, OUT_PDXGKARG_GETNODEMETADATA metadata) {
    UNREFERENCED_PARAMETER(handle);
    if (nodeOrdinal != 0) {
        return STATUS_INVALID_PARAMETER;
    }
    RtlZeroMemory(metadata, sizeof(*metadata));
    metadata->EngineType = DXGK_ENGINE_TYPE_OTHER;
    RtlStringCchCopyW(metadata->FriendlyName, DXGK_MAX_METADATA_NAME_LENGTH, L"Compute");
    metadata->GpuMmuSupported = FALSE;
    metadata->IoMmuSupported = FALSE;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarCalibrateGpuClock(IN_CONST_HANDLE handle, IN UINT32 nodeOrdinal, IN UINT32 engineOrdinal,
                                                 OUT_PDXGKARG_CALIBRATEGPUCLOCK calibration) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(nodeOrdinal);
    UNREFERENCED_PARAMETER(engineOrdinal);
    // Its clock is the computer's own
    LARGE_INTEGER frequency;
    LARGE_INTEGER now = KeQueryPerformanceCounter(&frequency);
    calibration->GpuFrequency = (ULONGLONG)frequency.QuadPart;
    calibration->GpuClockCounter = (ULONGLONG)now.QuadPart;
    calibration->CpuClockCounter = (ULONGLONG)now.QuadPart;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarFormatHistoryBuffer(IN_CONST_HANDLE context, IN DXGKARG_FORMATHISTORYBUFFER* format) {
    UNREFERENCED_PARAMETER(context);
    // Nothing writes timestamps here, so there are none to format
    format->NumTimestamps = 0;
    return STATUS_SUCCESS;
}

// ---- Devices, contexts and allocations ----

static NTSTATUS APIENTRY NectarCreateDevice(IN_CONST_HANDLE handle, INOUT_PDXGKARG_CREATEDEVICE create) {
    NECTAR_DEVICE* device = NectarAllocate(sizeof(NECTAR_DEVICE));
    if (device == NULL) {
        return STATUS_NO_MEMORY;
    }
    device->Adapter = (NECTAR_ADAPTER*)handle;
    device->DxgkDevice = create->hDevice;
    create->hDevice = device;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarDestroyDevice(IN_CONST_HANDLE handle) {
    ExFreePoolWithTag((PVOID)handle, NECTAR_TAG);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarCreateContext(IN_CONST_HANDLE handle, INOUT_PDXGKARG_CREATECONTEXT create) {
    NECTAR_CONTEXT* context = NectarAllocate(sizeof(NECTAR_CONTEXT));
    if (context == NULL) {
        return STATUS_NO_MEMORY;
    }
    context->Device = (NECTAR_DEVICE*)handle;
    context->NodeOrdinal = create->NodeOrdinal;
    context->EngineAffinity = create->EngineAffinity;
    create->hContext = context;
    create->ContextInfo.DmaBufferSize = DMA_BUFFER_SIZE;
    create->ContextInfo.DmaBufferSegmentSet = 0;
    create->ContextInfo.DmaBufferPrivateDataSize = 0;
    create->ContextInfo.AllocationListSize = 256;
    create->ContextInfo.PatchLocationListSize = 256;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarDestroyContext(IN_CONST_HANDLE handle) {
    ExFreePoolWithTag((PVOID)handle, NECTAR_TAG);
    return STATUS_SUCCESS;
}

// Nothing can be placed on the device yet, so allocations are refused, which a program sees as the
// device having no room
static NTSTATUS APIENTRY NectarCreateAllocation(IN_CONST_HANDLE handle, INOUT_PDXGKARG_CREATEALLOCATION create) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(create);
    return STATUS_NOT_SUPPORTED;
}

static NTSTATUS APIENTRY NectarDestroyAllocation(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_DESTROYALLOCATION destroy) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(destroy);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarDescribeAllocation(IN_CONST_HANDLE handle, INOUT_PDXGKARG_DESCRIBEALLOCATION describe) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(describe);
    return STATUS_NOT_SUPPORTED;
}

static NTSTATUS APIENTRY NectarGetStandardAllocationDriverData(IN_CONST_HANDLE handle, INOUT_PDXGKARG_GETSTANDARDALLOCATIONDRIVERDATA data) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(data);
    return STATUS_NOT_SUPPORTED;
}

static NTSTATUS APIENTRY NectarOpenAllocation(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_OPENALLOCATION open) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(open);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarCloseAllocation(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_CLOSEALLOCATION close) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(close);
    return STATUS_SUCCESS;
}

// ---- Work: each command finishes as soon as it's sent ----

typedef struct NECTAR_NOTIFY {
    NECTAR_ADAPTER* Adapter;
    DXGKARGCB_NOTIFY_INTERRUPT_DATA Data;
} NECTAR_NOTIFY;

// At the device's interrupt level, as DxgkCbNotifyInterrupt needs
static BOOLEAN NectarNotify(PVOID context) {
    NECTAR_NOTIFY* notify = (NECTAR_NOTIFY*)context;
    notify->Adapter->Dxgk.DxgkCbNotifyInterrupt(notify->Adapter->Dxgk.DeviceHandle, &notify->Data);
    return TRUE;
}

// Hands a notification to the scheduler as a GPU's interrupt would, then has it look at it from its
// DPC. Called with the lock held, at DISPATCH_LEVEL.
static VOID NectarSignal(NECTAR_ADAPTER* adapter, const DXGKARGCB_NOTIFY_INTERRUPT_DATA* data) {
    NECTAR_NOTIFY notify;
    BOOLEAN ignored = FALSE;
    notify.Adapter = adapter;
    notify.Data = *data;
    NTSTATUS status = adapter->Dxgk.DxgkCbSynchronizeExecution(adapter->Dxgk.DeviceHandle, NectarNotify, &notify, 0, &ignored);
    adapter->LastSynchronizeStatus = status;
    if (!NT_SUCCESS(status)) {
        // With no interrupt connected there may be nothing to synchronize with: the status escape
        // reports it, as work the scheduler never hears of finishing ends in a timeout
        if (adapter->SynchronizeFailures++ == 0) {
            DbgPrintEx(DPFLTR_IHVVIDEO_ID, DPFLTR_ERROR_LEVEL, "nectar_mcdm: DxgkCbSynchronizeExecution failed, 0x%08X\n", status);
        }
        return;
    }
    adapter->Dxgk.DxgkCbQueueDpc(adapter->Dxgk.DeviceHandle);
}

// Reports the newest work sent as finished, and then a preemption asked for. With the lock held.
static VOID NectarReport(NECTAR_ADAPTER* adapter) {
    DXGKARGCB_NOTIFY_INTERRUPT_DATA data;
    if (adapter->CompletedFence != adapter->SubmittedFence) {
        RtlZeroMemory(&data, sizeof(data));
        data.InterruptType = DXGK_INTERRUPT_DMA_COMPLETED;
        // A fence finished says every one before it on the engine has too
        data.DmaCompleted.SubmissionFenceId = adapter->SubmittedFence;
        data.DmaCompleted.NodeOrdinal = 0;
        data.DmaCompleted.EngineOrdinal = 0;
        adapter->CompletedFence = adapter->SubmittedFence;
        adapter->Completed++;
        NectarSignal(adapter, &data);
    }
    if (adapter->PreemptPending) {
        // Nothing is ever running, so there's nothing to stop
        RtlZeroMemory(&data, sizeof(data));
        data.InterruptType = DXGK_INTERRUPT_DMA_PREEMPTED;
        data.DmaPreempted.PreemptionFenceId = adapter->PreemptFence;
        data.DmaPreempted.LastCompletedFenceId = adapter->CompletedFence;
        data.DmaPreempted.NodeOrdinal = 0;
        data.DmaPreempted.EngineOrdinal = 0;
        adapter->PreemptPending = FALSE;
        NectarSignal(adapter, &data);
    }
}

static VOID NectarCompletionDpc(PKDPC dpc, PVOID context, PVOID argument1, PVOID argument2) {
    NECTAR_ADAPTER* adapter = (NECTAR_ADAPTER*)context;
    UNREFERENCED_PARAMETER(dpc);
    UNREFERENCED_PARAMETER(argument1);
    UNREFERENCED_PARAMETER(argument2);
    KLOCK_QUEUE_HANDLE held;
    KeAcquireInStackQueuedSpinLockAtDpcLevel(&adapter->Lock, &held);
    NectarReport(adapter);
    KeReleaseInStackQueuedSpinLockFromDpcLevel(&held);
}

// Called with the lock held
static VOID NectarReportSoon(NECTAR_ADAPTER* adapter) {
    if (adapter->CompletionMode == NECTAR_COMPLETE_AT_ONCE) {
        NectarReport(adapter);
    } else {
        KeInsertQueueDpc(&adapter->CompletionDpc, NULL, NULL);
    }
}

static NTSTATUS APIENTRY NectarSubmitCommand(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_SUBMITCOMMAND submit) {
    NECTAR_ADAPTER* adapter = (NECTAR_ADAPTER*)handle;
    KLOCK_QUEUE_HANDLE held;
    KeAcquireInStackQueuedSpinLock(&adapter->Lock, &held);
    adapter->SubmittedFence = submit->SubmissionFenceId;
    adapter->Submitted++;
    NectarReportSoon(adapter);
    KeReleaseInStackQueuedSpinLock(&held);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarPreemptCommand(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_PREEMPTCOMMAND preempt) {
    NECTAR_ADAPTER* adapter = (NECTAR_ADAPTER*)handle;
    KLOCK_QUEUE_HANDLE held;
    KeAcquireInStackQueuedSpinLock(&adapter->Lock, &held);
    adapter->PreemptPending = TRUE;
    adapter->PreemptFence = preempt->PreemptionFenceId;
    adapter->Preempted++;
    NectarReportSoon(adapter);
    KeReleaseInStackQueuedSpinLock(&held);
    return STATUS_SUCCESS;
}

static BOOLEAN APIENTRY NectarInterruptRoutine(IN_CONST_PVOID context, IN_ULONG messageNumber) {
    UNREFERENCED_PARAMETER(context);
    UNREFERENCED_PARAMETER(messageNumber);
    // There's no hardware to interrupt
    return FALSE;
}

static VOID APIENTRY NectarDpcRoutine(IN_CONST_PVOID context) {
    NECTAR_ADAPTER* adapter = (NECTAR_ADAPTER*)context;
    adapter->Dxgk.DxgkCbNotifyDpc(adapter->Dxgk.DeviceHandle);
}

static NTSTATUS APIENTRY NectarPatch(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_PATCH patch) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(patch);
    return STATUS_SUCCESS;
}

// A command buffer becomes a DMA buffer by being copied, as nothing reads either: a DMA buffer
// that isn't empty is one the scheduler surely sends on
static NTSTATUS APIENTRY NectarRender(IN_CONST_HANDLE handle, INOUT_PDXGKARG_RENDER render) {
    NECTAR_CONTEXT* context = (NECTAR_CONTEXT*)handle;
    UINT length = min(render->CommandLength, render->DmaSize);
    // The command buffer is the program's, which it can change or unmap meanwhile
    __try {
        RtlCopyMemory(render->pDmaBuffer, render->pCommand, length);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return STATUS_INVALID_PARAMETER;
    }
    render->pDmaBuffer = (PUCHAR)render->pDmaBuffer + length;
    InterlockedIncrement64(&context->Device->Adapter->Rendered);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarBuildPagingBuffer(IN_CONST_HANDLE handle, IN_PDXGKARG_BUILDPAGINGBUFFER build) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(build);
    // Nothing is in the segment, so moving, filling or discarding it needs no commands
    return STATUS_SUCCESS;
}

// ---- When the scheduler thinks the device has hung ----

static NTSTATUS APIENTRY NectarResetFromTimeout(IN_CONST_HANDLE handle) {
    UNREFERENCED_PARAMETER(handle);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarRestartFromTimeout(IN_CONST_HANDLE handle) {
    UNREFERENCED_PARAMETER(handle);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarCollectDbgInfo(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_COLLECTDBGINFO info) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(info);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarQueryDependentEngineGroup(IN_CONST_HANDLE handle, INOUT_DXGKARG_QUERYDEPENDENTENGINEGROUP query) {
    UNREFERENCED_PARAMETER(handle);
    query->DependentNodeOrdinalMask = 0;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarQueryEngineStatus(IN_CONST_HANDLE handle, INOUT_PDXGKARG_QUERYENGINESTATUS query) {
    UNREFERENCED_PARAMETER(handle);
    query->EngineStatus.Responsive = 1;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY NectarResetEngine(IN_CONST_HANDLE handle, INOUT_PDXGKARG_RESETENGINE reset) {
    NECTAR_ADAPTER* adapter = (NECTAR_ADAPTER*)handle;
    KLOCK_QUEUE_HANDLE held;
    KeAcquireInStackQueuedSpinLock(&adapter->Lock, &held);
    // Work sent and not yet reported is what's aborted
    reset->LastAbortedFenceId = adapter->SubmittedFence;
    adapter->CompletedFence = adapter->SubmittedFence;
    adapter->PreemptPending = FALSE;
    KeReleaseInStackQueuedSpinLock(&held);
    return STATUS_SUCCESS;
}

// Its clocks don't change, as there's nothing to clock
static VOID APIENTRY NectarSetStablePowerState(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_SETSTABLEPOWERSTATE args) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(args);
}

// For a GPU shared with virtual machines, which this one isn't
static NTSTATUS APIENTRY NectarSetVirtualMachineData(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_SETVIRTUALMACHINEDATA args) {
    UNREFERENCED_PARAMETER(handle);
    UNREFERENCED_PARAMETER(args);
    return STATUS_SUCCESS;
}

// Answers tests/mcdm_probe.cpp, which asks how the driver is doing
static NTSTATUS APIENTRY NectarEscape(IN_CONST_HANDLE handle, IN_CONST_PDXGKARG_ESCAPE escape) {
    NECTAR_ADAPTER* adapter = (NECTAR_ADAPTER*)handle;
    if (escape->PrivateDriverDataSize < sizeof(NECTAR_ESCAPE_HEADER)) {
        return STATUS_INVALID_PARAMETER;
    }
    NECTAR_ESCAPE_HEADER* header = (NECTAR_ESCAPE_HEADER*)escape->pPrivateDriverData;
    if (header->Magic != NECTAR_ESCAPE_MAGIC || header->Version != NECTAR_ESCAPE_VERSION) {
        return STATUS_INVALID_PARAMETER;
    }
    switch (header->Command) {
    case NECTAR_ESCAPE_STATUS: {
        if (escape->PrivateDriverDataSize < sizeof(NECTAR_ESCAPE_STATUS_DATA)) {
            return STATUS_BUFFER_TOO_SMALL;
        }
        NECTAR_ESCAPE_STATUS_DATA* out = (NECTAR_ESCAPE_STATUS_DATA*)header;
        KLOCK_QUEUE_HANDLE held;
        KeAcquireInStackQueuedSpinLock(&adapter->Lock, &held);
        out->CompletionMode = adapter->CompletionMode;
        out->MemoryBytes = adapter->MemoryBytes;
        out->Submitted = adapter->Submitted;
        out->Completed = adapter->Completed;
        out->Preempted = adapter->Preempted;
        out->Rendered = (ULONGLONG)adapter->Rendered;
        out->SynchronizeFailures = adapter->SynchronizeFailures;
        out->LastSynchronizeStatus = adapter->LastSynchronizeStatus;
        out->LastSubmittedFence = adapter->SubmittedFence;
        out->LastCompletedFence = adapter->CompletedFence;
        KeReleaseInStackQueuedSpinLock(&held);
        header->Status = STATUS_SUCCESS;
        return STATUS_SUCCESS;
    }
    default:
        header->Status = STATUS_NOT_SUPPORTED;
        return STATUS_NOT_SUPPORTED;
    }
}

// ---- Entry ----

DRIVER_INITIALIZE DriverEntry;

NTSTATUS DriverEntry(PDRIVER_OBJECT driver, PUNICODE_STRING registryPath) {
    DRIVER_INITIALIZATION_DATA init;
    RtlZeroMemory(&init, sizeof(init));
    init.Version = DXGKDDI_INTERFACE_VERSION;

    init.DxgkDdiAddDevice = NectarAddDevice;
    init.DxgkDdiStartDevice = NectarStartDevice;
    init.DxgkDdiStopDevice = NectarStopDevice;
    init.DxgkDdiRemoveDevice = NectarRemoveDevice;
    init.DxgkDdiDispatchIoRequest = NectarDispatchIoRequest;
    init.DxgkDdiInterruptRoutine = NectarInterruptRoutine;
    init.DxgkDdiDpcRoutine = NectarDpcRoutine;
    init.DxgkDdiQueryChildRelations = NectarQueryChildRelations;
    init.DxgkDdiQueryChildStatus = NectarQueryChildStatus;
    init.DxgkDdiQueryDeviceDescriptor = NectarQueryDeviceDescriptor;
    init.DxgkDdiSetPowerState = NectarSetPowerState;
    init.DxgkDdiResetDevice = NectarResetDevice;
    init.DxgkDdiUnload = NectarUnload;
    init.DxgkDdiQueryInterface = NectarQueryInterface;
    init.DxgkDdiControlEtwLogging = NectarControlEtwLogging;

    init.DxgkDdiQueryAdapterInfo = NectarQueryAdapterInfo;
    init.DxgkDdiCreateDevice = NectarCreateDevice;
    init.DxgkDdiDestroyDevice = NectarDestroyDevice;
    init.DxgkDdiCreateContext = NectarCreateContext;
    init.DxgkDdiDestroyContext = NectarDestroyContext;
    init.DxgkDdiCreateAllocation = NectarCreateAllocation;
    init.DxgkDdiDestroyAllocation = NectarDestroyAllocation;
    init.DxgkDdiDescribeAllocation = NectarDescribeAllocation;
    init.DxgkDdiGetStandardAllocationDriverData = NectarGetStandardAllocationDriverData;
    init.DxgkDdiOpenAllocation = NectarOpenAllocation;
    init.DxgkDdiCloseAllocation = NectarCloseAllocation;

    init.DxgkDdiPatch = NectarPatch;
    init.DxgkDdiRender = NectarRender;
    init.DxgkDdiSubmitCommand = NectarSubmitCommand;
    init.DxgkDdiPreemptCommand = NectarPreemptCommand;
    init.DxgkDdiBuildPagingBuffer = NectarBuildPagingBuffer;

    init.DxgkDdiResetFromTimeout = NectarResetFromTimeout;
    init.DxgkDdiRestartFromTimeout = NectarRestartFromTimeout;
    init.DxgkDdiEscape = NectarEscape;
    init.DxgkDdiCollectDbgInfo = NectarCollectDbgInfo;
    init.DxgkDdiQueryDependentEngineGroup = NectarQueryDependentEngineGroup;
    init.DxgkDdiQueryEngineStatus = NectarQueryEngineStatus;
    init.DxgkDdiResetEngine = NectarResetEngine;
    init.DxgkDdiGetNodeMetadata = NectarGetNodeMetadata;
    init.DxgkDdiCalibrateGpuClock = NectarCalibrateGpuClock;
    init.DxgkDdiFormatHistoryBuffer = NectarFormatHistoryBuffer;
    init.DxgkDdiSetStablePowerState = NectarSetStablePowerState;
    init.DxgkDdiSetVirtualMachineData = NectarSetVirtualMachineData;

    return DxgkInitialize(driver, registryPath, &init);
}
