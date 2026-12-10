// screen-probe: the colour the screen really shows at a point, through DXGI Desktop Duplication. GDI reads of
// the screen or of a window miss what a flip-model swapchain shows, as Nectar's own presenter does; this
// reads the output as composed and scanned out.
//
// Build, in a Visual Studio x64 prompt:
//   cl /nologo /O2 /EHsc screen_probe.cpp /link d3d11.lib dxgi.lib
//
// Usage: screen_probe <x> <y> [tries]
// Prints "screen r g b" for the point, in desktop coordinates on the first output, or a reason it couldn't.

#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <cstdio>
#include <cstdlib>

template <typename T> static void release(T*& thing) {
    if (thing) {
        thing->Release();
        thing = nullptr;
    }
}

int main(int count, char** arguments) {
    if (count < 3) {
        std::fprintf(stderr, "usage: screen_probe <x> <y> [tries]\n");
        return 2;
    }
    int x = std::atoi(arguments[1]), y = std::atoi(arguments[2]);
    int tries = count > 3 ? std::atoi(arguments[3]) : 10;
    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* context = nullptr;
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, &context))) {
        std::puts("no Direct3D 11 device");
        return 1;
    }
    IDXGIDevice* dxgi = nullptr;
    IDXGIAdapter* adapter = nullptr;
    IDXGIOutput* output = nullptr;
    IDXGIOutput1* output1 = nullptr;
    IDXGIOutputDuplication* duplication = nullptr;
    device->QueryInterface(__uuidof(IDXGIDevice), (void**)&dxgi);
    dxgi->GetAdapter(&adapter);
    // The output is on whichever adapter drives the screen: look on each until one has an output
    if (FAILED(adapter->EnumOutputs(0, &output))) {
        IDXGIFactory1* factory = nullptr;
        CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&factory);
        for (UINT index = 0; factory && !output; index++) {
            IDXGIAdapter1* other = nullptr;
            if (factory->EnumAdapters1(index, &other) == DXGI_ERROR_NOT_FOUND) break;
            if (SUCCEEDED(other->EnumOutputs(0, &output))) {
                release(context);
                release(device);
                D3D11CreateDevice(other, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &device, nullptr, &context);
            }
            other->Release();
        }
        release(factory);
    }
    if (!output || FAILED(output->QueryInterface(__uuidof(IDXGIOutput1), (void**)&output1))) {
        std::puts("no output to duplicate");
        return 1;
    }
    HRESULT duplicated = output1->DuplicateOutput(device, &duplication);
    if (FAILED(duplicated)) {
        std::printf("no duplication of the screen: 0x%08lx\n", duplicated);
        return 1;
    }
    DXGI_OUTPUT_DESC described;
    output->GetDesc(&described);
    x -= described.DesktopCoordinates.left;
    y -= described.DesktopCoordinates.top;
    for (int attempt = 0; attempt < tries; attempt++) {
        DXGI_OUTDUPL_FRAME_INFO info;
        IDXGIResource* resource = nullptr;
        HRESULT got = duplication->AcquireNextFrame(200, &info, &resource);
        if (got == DXGI_ERROR_WAIT_TIMEOUT) continue;
        if (FAILED(got)) {
            std::printf("no frame of the screen: 0x%08lx\n", got);
            return 1;
        }
        // The first frame may be only the pointer moving
        if (info.LastPresentTime.QuadPart == 0 && attempt + 1 < tries) {
            release(resource);
            duplication->ReleaseFrame();
            continue;
        }
        ID3D11Texture2D* texture = nullptr;
        resource->QueryInterface(__uuidof(ID3D11Texture2D), (void**)&texture);
        D3D11_TEXTURE2D_DESC desc;
        texture->GetDesc(&desc);
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        desc.MiscFlags = 0;
        ID3D11Texture2D* staging = nullptr;
        device->CreateTexture2D(&desc, nullptr, &staging);
        context->CopyResource(staging, texture);
        D3D11_MAPPED_SUBRESOURCE mapped;
        if (x < 0 || y < 0 || (UINT)x >= desc.Width || (UINT)y >= desc.Height || FAILED(context->Map(staging, 0, D3D11_MAP_READ, 0, &mapped))) {
            std::puts("the point is off the screen");
            return 1;
        }
        const unsigned char* pixel = (const unsigned char*)mapped.pData + (size_t)y * mapped.RowPitch + (size_t)x * 4;
        std::printf("screen %u %u %u\n", pixel[2], pixel[1], pixel[0]);
        context->Unmap(staging, 0);
        release(staging);
        release(texture);
        release(resource);
        duplication->ReleaseFrame();
        return 0;
    }
    std::puts("the screen didn't change");
    return 1;
}
