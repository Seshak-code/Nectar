// mcdm_probe.exe: checks nectar_mcdm.sys from a program, in the test-signed VM it's tried in.
//
// It finds the device by its hardware ID, Root\NectarCompute, and so never sends Nectar's escape to
// another driver. Then it answers the README's open questions as far as a program can:
//  1. whether Windows started the driver: the device has a display adapter interface, which opens;
//  2. whether finished work reaches the scheduler: command buffers sent through D3DKMTRender, each
//     followed by a CPU notification that the scheduler sets only once the work before it is done;
//  3. what Task Manager has to go on: the adapter's type, engines and memory segment.
// The driver's own counters, read before and after through its status escape, say what it saw.
//
// Elsewhere, on a computer without the driver, it lists the display adapters and says it found none.
// Run with -n <count> to send that many command buffers (100 by default).
//
// -signal-only <instance ID start> checks the probe itself on another adapter, such as ROOT\BasicRender:
// it sends no command buffers and no escapes there, only notifications on an empty context.

#include <windows.h>
#include <winternl.h>
#include <cfgmgr32.h>
#include <initguid.h>
#include <devpkey.h>
#include <ntddvdeo.h>
#include <d3dkmthk.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "nectar_escape.h"

static const wchar_t* HARDWARE_ID = L"Root\\NectarCompute";

// Whether a device instance has the hardware ID among its own
static bool is_nectar(const wchar_t* instance) {
    DEVINST node = 0;
    if (CM_Locate_DevNodeW(&node, (DEVINSTID_W)instance, CM_LOCATE_DEVNODE_NORMAL) != CR_SUCCESS) {
        return false;
    }
    wchar_t ids[2048] = {};
    ULONG size = sizeof(ids);
    DEVPROPTYPE type = 0;
    if (CM_Get_DevNode_PropertyW(node, &DEVPKEY_Device_HardwareIds, &type, (PBYTE)ids, &size, 0) != CR_SUCCESS) {
        return false;
    }
    for (const wchar_t* id = ids; *id; id += wcslen(id) + 1) {
        if (_wcsicmp(id, HARDWARE_ID) == 0) {
            return true;
        }
    }
    return false;
}

// The display adapter interfaces present, each with whether it's the one wanted: Nectar's, or the first
// whose instance ID starts with `prefix`. Prints them as it goes.
static bool find_adapter(const wchar_t* prefix, wchar_t* found, size_t capacity) {
    ULONG length = 0;
    if (CM_Get_Device_Interface_List_SizeW(&length, (LPGUID)&GUID_DISPLAY_DEVICE_ARRIVAL, NULL, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS) {
        printf("FAIL the display adapters couldn't be listed\n");
        return false;
    }
    wchar_t* list = (wchar_t*)calloc(length + 1, sizeof(wchar_t));
    if (CM_Get_Device_Interface_ListW((LPGUID)&GUID_DISPLAY_DEVICE_ARRIVAL, NULL, list, length, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS) {
        printf("FAIL the display adapters couldn't be listed\n");
        free(list);
        return false;
    }
    bool any = false;
    for (const wchar_t* path = list; *path; path += wcslen(path) + 1) {
        wchar_t instance[512] = {};
        ULONG size = sizeof(instance);
        DEVPROPTYPE type = 0;
        bool known = CM_Get_Device_Interface_PropertyW(path, &DEVPKEY_Device_InstanceId, &type, (PBYTE)instance, &size, 0) == CR_SUCCESS;
        bool wanted = known && (prefix == NULL ? is_nectar(instance) : _wcsnicmp(instance, prefix, wcslen(prefix)) == 0);
        printf("adapter      %ls%s\n", instance[0] ? instance : path, wanted && !any ? "  <- this one" : "");
        if (wanted && !any) {
            wcsncpy_s(found, capacity, path, _TRUNCATE);
            any = true;
        }
    }
    free(list);
    return any;
}

static bool status(D3DKMT_HANDLE adapter, NECTAR_ESCAPE_STATUS_DATA* out) {
    memset(out, 0, sizeof(*out));
    out->Header.Magic = NECTAR_ESCAPE_MAGIC;
    out->Header.Version = NECTAR_ESCAPE_VERSION;
    out->Header.Command = NECTAR_ESCAPE_STATUS;
    D3DKMT_ESCAPE escape = {};
    escape.hAdapter = adapter;
    escape.Type = D3DKMT_ESCAPE_DRIVERPRIVATE;
    escape.pPrivateDriverData = out;
    escape.PrivateDriverDataSize = sizeof(*out);
    NTSTATUS result = D3DKMTEscape(&escape);
    if (result != 0) {
        printf("FAIL the status escape: 0x%08lX\n", (unsigned long)result);
        return false;
    }
    return true;
}

static void print_status(const char* when, const NECTAR_ESCAPE_STATUS_DATA* s) {
    printf("driver       %s: %s, %llu MB; %llu rendered, %llu sent, %llu reported finished, %llu preempted; fences %lu sent, %lu finished",
           when, s->CompletionMode == NECTAR_COMPLETE_AT_ONCE ? "finishes inside SubmitCommand" : "finishes from its DPC",
           s->MemoryBytes >> 20, s->Rendered, s->Submitted, s->Completed, s->Preempted, s->LastSubmittedFence, s->LastCompletedFence);
    if (s->SynchronizeFailures != 0) {
        printf("; DxgkCbSynchronizeExecution failed %llu times, last 0x%08lX", s->SynchronizeFailures, (unsigned long)s->LastSynchronizeStatus);
    }
    printf("\n");
}

// What Task Manager has to go on
static void describe(D3DKMT_HANDLE adapter, LUID luid) {
    D3DKMT_ADAPTERTYPE kind = {};
    D3DKMT_QUERYADAPTERINFO query = {};
    query.hAdapter = adapter;
    query.Type = KMTQAITYPE_ADAPTERTYPE;
    query.pPrivateDriverData = &kind;
    query.PrivateDriverDataSize = sizeof(kind);
    if (D3DKMTQueryAdapterInfo(&query) == 0) {
        printf("type         render %u, display %u, software %u, compute only %u, prototype %u\n", kind.RenderSupported, kind.DisplaySupported,
               kind.SoftwareDevice, kind.ComputeOnly, kind.Prototype);
    } else {
        printf("type         not answered\n");
    }
    D3DKMT_QUERYSTATISTICS statistics = {};
    statistics.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
    statistics.AdapterLuid = luid;
    if (D3DKMTQueryStatistics(&statistics) != 0) {
        printf("statistics   not answered\n");
        return;
    }
    ULONG segments = statistics.QueryResult.AdapterInformation.NbSegments;
    ULONG nodes = statistics.QueryResult.AdapterInformation.NodeCount;
    printf("statistics   %lu engines, %lu memory segments\n", nodes, segments);
    for (ULONG segment = 0; segment < segments; segment++) {
        D3DKMT_QUERYSTATISTICS one = {};
        one.Type = D3DKMT_QUERYSTATISTICS_SEGMENT;
        one.AdapterLuid = luid;
        one.QuerySegment.SegmentId = segment;
        if (D3DKMTQueryStatistics(&one) == 0) {
            printf("segment %lu    %llu MB it can hold, %llu MB in use\n", segment, one.QueryResult.SegmentInformation.CommitLimit >> 20,
                   one.QueryResult.SegmentInformation.BytesCommitted >> 20);
        }
    }
}

int wmain(int argc, wchar_t** argv) {
    unsigned count = 100;
    const wchar_t* signal_only = NULL;
    for (int i = 1; i + 1 < argc; i++) {
        if (wcscmp(argv[i], L"-n") == 0) {
            count = (unsigned)_wtoi(argv[++i]);
        } else if (wcscmp(argv[i], L"-signal-only") == 0) {
            signal_only = argv[++i];
        }
    }
    bool nectar = signal_only == NULL;
    wchar_t path[1024] = {};
    if (!find_adapter(signal_only, path, ARRAYSIZE(path))) {
        if (nectar) {
            printf("none         no adapter has the hardware ID %ls: the driver isn't installed, or Windows didn't start it\n", HARDWARE_ID);
        } else {
            printf("none         no adapter's instance ID starts %ls\n", signal_only);
        }
        return 2;
    }

    D3DKMT_OPENADAPTERFROMDEVICENAME open = {};
    open.pDeviceName = path;
    NTSTATUS result = D3DKMTOpenAdapterFromDeviceName(&open);
    if (result != 0) {
        printf("FAIL its adapter wouldn't open: 0x%08lX\n", (unsigned long)result);
        return 1;
    }
    printf(nectar ? "opened       question 1: Windows started the driver, and its adapter opens\n" : "opened       its adapter\n");
    describe(open.hAdapter, open.AdapterLuid);
    NECTAR_ESCAPE_STATUS_DATA before = {}, after = {};
    if (nectar) {
        if (!status(open.hAdapter, &before)) {
            return 1;
        }
        print_status("before", &before);
    }

    // Work through the scheduler: a context on the one engine, command buffers, and a notification after each
    D3DKMT_CREATEDEVICE device = {};
    device.hAdapter = open.hAdapter;
    if ((result = D3DKMTCreateDevice(&device)) != 0) {
        printf("FAIL D3DKMTCreateDevice: 0x%08lX\n", (unsigned long)result);
        return 1;
    }
    D3DKMT_CREATECONTEXT context = {};
    context.hDevice = device.hDevice;
    context.NodeOrdinal = 0;
    context.EngineAffinity = 1;
    context.ClientHint = D3DKMT_CLIENTHINT_UNKNOWN;
    if ((result = D3DKMTCreateContext(&context)) != 0) {
        printf("FAIL D3DKMTCreateContext: 0x%08lX\n", (unsigned long)result);
        return 1;
    }
    HANDLE event = CreateEventW(NULL, FALSE, FALSE, NULL);
    D3DKMT_CREATESYNCHRONIZATIONOBJECT2 sync = {};
    sync.hDevice = device.hDevice;
    sync.Info.Type = D3DDDI_CPU_NOTIFICATION;
    sync.Info.CPUNotification.Event = event;
    if ((result = D3DKMTCreateSynchronizationObject2(&sync)) != 0) {
        printf("FAIL D3DKMTCreateSynchronizationObject2: 0x%08lX\n", (unsigned long)result);
        return 1;
    }

    void* commands = context.pCommandBuffer;
    UINT commands_size = context.CommandBufferSize;
    unsigned finished = 0;
    double slowest = 0, total = 0;
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    for (unsigned i = 0; i < count; i++) {
        LARGE_INTEGER started;
        QueryPerformanceCounter(&started);
        // Another driver reads command buffers as its own commands, so none go to it
        if (nectar) {
            if (commands == NULL || commands_size < 64) {
                printf("FAIL no command buffer to write into\n");
                break;
            }
            memset(commands, (int)(i & 0xFF), 64);
            D3DKMT_RENDER render = {};
            render.hContext = context.hContext;
            render.CommandOffset = 0;
            render.CommandLength = 64;
            render.NewCommandBufferSize = commands_size;
            render.NewAllocationListSize = context.AllocationListSize;
            render.NewPatchLocationListSize = context.PatchLocationListSize;
            if ((result = D3DKMTRender(&render)) != 0) {
                printf("FAIL D3DKMTRender: 0x%08lX\n", (unsigned long)result);
                break;
            }
            commands = render.pNewCommandBuffer;
            commands_size = render.NewCommandBufferSize;
        }
        D3DKMT_SIGNALSYNCHRONIZATIONOBJECT2 signal = {};
        signal.hContext = context.hContext;
        signal.ObjectCount = 1;
        signal.ObjectHandleArray[0] = sync.hSyncObject;
        if ((result = D3DKMTSignalSynchronizationObject2(&signal)) != 0) {
            printf("FAIL D3DKMTSignalSynchronizationObject2: 0x%08lX\n", (unsigned long)result);
            break;
        }
        // Past the scheduler's two seconds, it would have reset the engine
        if (WaitForSingleObject(event, 3000) != WAIT_OBJECT_0) {
            printf("FAIL command buffer %u never finished, as far as the scheduler knows\n", i);
            break;
        }
        LARGE_INTEGER ended;
        QueryPerformanceCounter(&ended);
        double ms = (double)(ended.QuadPart - started.QuadPart) * 1000.0 / (double)frequency.QuadPart;
        total += ms;
        slowest = ms > slowest ? ms : slowest;
        finished++;
    }
    if (finished == count && count > 0) {
        printf(nectar ? "work         question 2: %u command buffers each finished, %.3f ms on average, slowest %.3f ms\n"
                      : "signals      %u notifications each came, %.3f ms on average, slowest %.3f ms\n",
               count, total / count, slowest);
    }
    if (nectar && status(open.hAdapter, &after)) {
        print_status("after", &after);
    }

    D3DKMT_DESTROYSYNCHRONIZATIONOBJECT destroy_sync = {};
    destroy_sync.hSyncObject = sync.hSyncObject;
    D3DKMTDestroySynchronizationObject(&destroy_sync);
    D3DKMT_DESTROYCONTEXT destroy_context = {};
    destroy_context.hContext = context.hContext;
    D3DKMTDestroyContext(&destroy_context);
    D3DKMT_DESTROYDEVICE destroy_device = {};
    destroy_device.hDevice = device.hDevice;
    D3DKMTDestroyDevice(&destroy_device);
    D3DKMT_CLOSEADAPTER close = {};
    close.hAdapter = open.hAdapter;
    D3DKMTCloseAdapter(&close);
    CloseHandle(event);
    bool passed = finished == count && (!nectar || (after.Completed > before.Completed && after.SynchronizeFailures == before.SynchronizeFailures));
    printf("%s\n", !passed ? "FAIL see above" : nectar ? "PASS work sent to the device is reported finished" : "PASS the probe's notifications work on this adapter");
    return passed ? 0 : 1;
}
