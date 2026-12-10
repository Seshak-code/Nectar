// d3d12-probe: an ordinary Direct3D 12 program, to run through vkd3d-proton and Nectar's Vulkan driver as a
// Direct3D 12 game does, without the game. Each frame clears the back buffer to a colour of its own and
// presents. It says which adapter it got and how fast frames went, and checks the colour on screen.
//
// Build, in a Visual Studio x64 prompt:
//   cl /nologo /EHsc /O2 /MT d3d12_probe.cpp /link d3d12.lib dxgi.lib user32.lib gdi32.lib
// Run through vkd3d-proton and Nectar: vkd3d-proton's x64 d3d12.dll and d3d12core.dll and DXVK's dxgi.dll
// beside it, VK_DRIVER_FILES, and VKD3D_FILTER_DEVICE_NAME=(Nectar).
//
// Usage: d3d12_probe [--frames N] [--size WxH]

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void fail(const char* what, HRESULT result) {
    std::printf("FAIL %s: 0x%08lx\n", what, static_cast<unsigned long>(result));
    std::exit(1);
}

static void check(const char* what, HRESULT result) {
    if (FAILED(result)) fail(what, result);
}

static LRESULT CALLBACK window_procedure(HWND window, UINT message, WPARAM w, LPARAM l) {
    if (message == WM_DESTROY) {
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, message, w, l);
}

// A colour for each frame, as 0..1 floats and as the bytes GDI gives back
static void colour_of(unsigned frame, float rgba[4], unsigned char bytes[3]) {
    static const unsigned char colours[3][3] = {{229, 25, 25}, {25, 204, 51}, {25, 51, 229}};
    const unsigned char* c = colours[(frame / 30) % 3];
    for (int i = 0; i < 3; i++) {
        bytes[i] = c[i];
        rgba[i] = c[i] / 255.0f;
    }
    rgba[3] = 1.0f;
}

int main(int argc, char** argv) {
    unsigned frames = 600, width = 1280, height = 720;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--frames")) frames = static_cast<unsigned>(std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--size")) std::sscanf(argv[i + 1], "%ux%u", &width, &height);
        else {
            std::printf("usage: d3d12_probe [--frames N] [--size WxH]\n");
            return 2;
        }
    }
    auto started = std::chrono::steady_clock::now();

    WNDCLASSW kind = {};
    kind.lpfnWndProc = window_procedure;
    kind.hInstance = GetModuleHandleW(nullptr);
    kind.lpszClassName = L"d3d12_probe";
    RegisterClassW(&kind);
    RECT area = {0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    AdjustWindowRect(&area, WS_OVERLAPPEDWINDOW, FALSE);
    HWND window = CreateWindowW(kind.lpszClassName, L"d3d12_probe", WS_OVERLAPPEDWINDOW | WS_VISIBLE, 40, 40, area.right - area.left,
                                area.bottom - area.top, nullptr, nullptr, kind.hInstance, nullptr);
    if (!window) fail("CreateWindow", HRESULT_FROM_WIN32(GetLastError()));

    IDXGIFactory4* factory = nullptr;
    check("CreateDXGIFactory1", CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    IDXGIAdapter1* adapter = nullptr;
    check("EnumAdapters1", factory->EnumAdapters1(0, &adapter));
    DXGI_ADAPTER_DESC1 description = {};
    adapter->GetDesc1(&description);
    char name[128] = {};
    WideCharToMultiByte(CP_UTF8, 0, description.Description, -1, name, sizeof(name) - 1, nullptr, nullptr);

    ID3D12Device* device = nullptr;
    check("D3D12CreateDevice", D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
    D3D12_COMMAND_QUEUE_DESC queue_description = {};
    queue_description.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ID3D12CommandQueue* queue = nullptr;
    check("CreateCommandQueue", device->CreateCommandQueue(&queue_description, IID_PPV_ARGS(&queue)));

    const UINT buffers = 3;
    DXGI_SWAP_CHAIN_DESC1 chain_description = {};
    chain_description.Width = width;
    chain_description.Height = height;
    chain_description.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    chain_description.SampleDesc.Count = 1;
    chain_description.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    chain_description.BufferCount = buffers;
    chain_description.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    IDXGISwapChain1* chain1 = nullptr;
    check("CreateSwapChainForHwnd", factory->CreateSwapChainForHwnd(queue, window, &chain_description, nullptr, nullptr, &chain1));
    IDXGISwapChain3* chain = nullptr;
    check("IDXGISwapChain3", chain1->QueryInterface(IID_PPV_ARGS(&chain)));

    D3D12_DESCRIPTOR_HEAP_DESC heap_description = {};
    heap_description.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    heap_description.NumDescriptors = buffers;
    ID3D12DescriptorHeap* heap = nullptr;
    check("CreateDescriptorHeap", device->CreateDescriptorHeap(&heap_description, IID_PPV_ARGS(&heap)));
    UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    ID3D12Resource* targets[buffers] = {};
    ID3D12CommandAllocator* allocators[buffers] = {};
    for (UINT i = 0; i < buffers; i++) {
        check("GetBuffer", chain->GetBuffer(i, IID_PPV_ARGS(&targets[i])));
        D3D12_CPU_DESCRIPTOR_HANDLE handle = heap->GetCPUDescriptorHandleForHeapStart();
        handle.ptr += static_cast<SIZE_T>(i) * step;
        device->CreateRenderTargetView(targets[i], nullptr, handle);
        check("CreateCommandAllocator", device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocators[i])));
    }
    ID3D12GraphicsCommandList* list = nullptr;
    check("CreateCommandList", device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[0], nullptr, IID_PPV_ARGS(&list)));
    list->Close();
    ID3D12Fence* fence = nullptr;
    check("CreateFence", device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    HANDLE fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    UINT64 done_by[buffers] = {};
    UINT64 next_value = 1;
    std::printf("adapter      %s\n", name);
    std::printf("setup        %lld ms\n",
                static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count()));

    auto wait_for = [&](UINT64 value) {
        if (fence->GetCompletedValue() < value) {
            check("SetEventOnCompletion", fence->SetEventOnCompletion(value, fence_event));
            WaitForSingleObject(fence_event, INFINITE);
        }
    };
    auto barrier = [&](ID3D12Resource* target, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = target;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = from;
        b.Transition.StateAfter = to;
        list->ResourceBarrier(1, &b);
    };

    auto loop_started = std::chrono::steady_clock::now();
    double longest = 0;
    auto last = loop_started;
    unsigned char expected[3] = {};
    for (unsigned frame = 0; frame < frames; frame++) {
        MSG message;
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        UINT index = chain->GetCurrentBackBufferIndex();
        wait_for(done_by[index]);
        check("Reset allocator", allocators[index]->Reset());
        check("Reset list", list->Reset(allocators[index], nullptr));
        barrier(targets[index], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        D3D12_CPU_DESCRIPTOR_HANDLE handle = heap->GetCPUDescriptorHandleForHeapStart();
        handle.ptr += static_cast<SIZE_T>(index) * step;
        float rgba[4];
        colour_of(frame, rgba, expected);
        list->ClearRenderTargetView(handle, rgba, 0, nullptr);
        barrier(targets[index], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        check("Close", list->Close());
        ID3D12CommandList* lists[] = {list};
        queue->ExecuteCommandLists(1, lists);
        check("Present", chain->Present(0, 0));
        check("Signal", queue->Signal(fence, next_value));
        done_by[index] = next_value++;
        auto now = std::chrono::steady_clock::now();
        longest = (std::max)(longest, std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
    }
    wait_for(next_value - 1);
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - loop_started).count();
    std::printf("frames       %u of %ux%u in %.2f s: %.1f frames/s\n", frames, width, height, seconds, frames / seconds);
    std::printf("longest      frame %.0f ms\n", longest);

    // What's on screen: frames are on their way after Present, so the last one shows a little later
    Sleep(500);
    HDC screen = GetDC(window);
    COLORREF seen = GetPixel(screen, static_cast<int>(width / 2), static_cast<int>(height / 2));
    ReleaseDC(window, screen);
    int r = GetRValue(seen), g = GetGValue(seen), b = GetBValue(seen);
    std::printf("on screen    centre (%d, %d, %d), last frame's (%d, %d, %d)\n", r, g, b, expected[0], expected[1], expected[2]);
    bool close = std::abs(r - expected[0]) < 12 && std::abs(g - expected[1]) < 12 && std::abs(b - expected[2]) < 12;
    std::printf("%s %s: Direct3D 12 frames, on screen\n", close ? "PASS" : "FAIL", name);
    DestroyWindow(window);
    return close ? 0 : 1;
}
