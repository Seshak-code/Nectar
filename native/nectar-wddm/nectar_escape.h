// What nectar_mcdm.sys answers through D3DKMTEscape, shared by the driver and tests/mcdm_probe.cpp.
// Fixed-width fields only, so the layout is the same in the kernel and in a program.

#pragma once

#define NECTAR_ESCAPE_MAGIC 0x5254434Eu // "NCTR"
#define NECTAR_ESCAPE_VERSION 1u

// Commands
#define NECTAR_ESCAPE_STATUS 1u

// How finished work is reported
#define NECTAR_COMPLETE_AT_ONCE 0u   // inside SubmitCommand
#define NECTAR_COMPLETE_FROM_DPC 1u  // from the driver's own DPC, after SubmitCommand returns, as hardware does

typedef struct NECTAR_ESCAPE_HEADER {
    unsigned long Magic;
    unsigned long Version;
    unsigned long Command;
    // Set by the driver: 0, or an NTSTATUS saying why the command failed
    long Status;
} NECTAR_ESCAPE_HEADER;

typedef struct NECTAR_ESCAPE_STATUS_DATA {
    NECTAR_ESCAPE_HEADER Header;
    unsigned long CompletionMode;
    unsigned long Reserved;
    unsigned long long MemoryBytes;
    // DMA buffers the scheduler sent, those reported finished, and preemptions asked for
    unsigned long long Submitted;
    unsigned long long Completed;
    unsigned long long Preempted;
    // Command buffers turned into DMA buffers
    unsigned long long Rendered;
    // Times DxgkCbSynchronizeExecution failed, which leaves work unreported, and its last status
    unsigned long long SynchronizeFailures;
    long LastSynchronizeStatus;
    unsigned long LastSubmittedFence;
    unsigned long LastCompletedFence;
    unsigned long Reserved2;
} NECTAR_ESCAPE_STATUS_DATA;
