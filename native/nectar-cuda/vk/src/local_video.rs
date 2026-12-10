//! Decoding video frames on this computer's own GPU, with nectar-vk-wire's GpuDecoder, unless
//! NECTAR_VK_GPU_DECODE=0. This driver can't go through the Vulkan loader for that: the program's loader may have been
//! told to see Nectar's driver alone, and using it from inside one of its own drivers would be asking it
//! to load this one again. So it reads where the computer's Vulkan drivers are registered, as the loader
//! does, leaves out its own, and loads the GPU vendor's driver itself, through the interface every Vulkan
//! driver gives its loader (vk_icdGetInstanceProcAddr). The instance and device it makes there are its
//! own: the program never sees them.
//!
//! Where it can, it also shows the pictures itself, with a swapchain of its own on the program's window, so
//! the CPU never touches them: no copy back across PCIe, which took 9 ms of a 2560x1440 frame on an RTX 2070
//! Super left at its idle clocks, and no drawing with GDI. A GPU whose compute queue can't blit or present
//! to the window decodes into memory instead, and GDI draws.

use std::ffi::{CStr, OsString, c_char, c_void};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::time::Duration;
use std::{mem, ptr};

use nectar_vk_sys::*;
use nectar_vk_wire::video_decode_vk::{self, GpuDecoder, decode_families};
use nectar_vk_wire::video_decode_vk::Target;
use windows_sys::Win32::Foundation::{ERROR_SUCCESS, HWND, RECT};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
use windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect;
use windows_sys::Win32::System::Registry::{
    HKEY, HKEY_LOCAL_MACHINE, KEY_READ, RRF_RT_REG_DWORD, RRF_RT_REG_MULTI_SZ, RRF_RT_REG_SZ, RegCloseKey, RegEnumKeyExW, RegEnumValueW, RegGetValueW,
    RegOpenKeyExW,
};

/// The display adapters' class, under which each GPU's driver names its Vulkan driver
const DISPLAY_CLASS: &str = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
/// Where Vulkan drivers that aren't a display adapter's are listed
const KHRONOS_DRIVERS: &str = r"SOFTWARE\Khronos\Vulkan\Drivers";

type NegotiateVersion = unsafe extern "system" fn(*mut u32) -> VkResult;

#[repr(C)]
struct Win32SurfaceCreateInfo {
    s_type: VkStructureType,
    next: *const c_void,
    flags: u32,
    instance: *mut c_void,
    window: HWND,
}

type CreateWin32Surface = unsafe extern "system" fn(VkInstance, *const Win32SurfaceCreateInfo, *const VkAllocationCallbacks, *mut VkSurfaceKHR) -> VkResult;

/// How long to wait for a swapchain's image before giving up on showing a frame
const ACQUIRE_WAIT: u64 = 1_000_000_000;

macro_rules! load {
    ($find:expr, $name:literal, $pfn:ty) => {
        mem::transmute::<PFN_vkVoidFunction, Option<$pfn>>($find($name)).ok_or(concat!("no ", stringify!($name)))?
    };
}

/// A swapchain of this computer's GPU on the program's window, which the decoder writes the pictures onto
struct Presenter {
    window: HWND,
    physical: VkPhysicalDevice,
    device: VkDevice,
    queue: VkQueue,
    surface: VkSurfaceKHR,
    swapchain: VkSwapchainKHR,
    images: Vec<VkImage>,
    extent: (u32, u32),
    /// One for each acquire, by turns, and one for each image's colours being written
    acquired: Vec<VkSemaphore>,
    rendered: Vec<VkSemaphore>,
    next: usize,
    /// Made again before the next frame: the window changed, or a frame went wrong half way
    stale: bool,
    capabilities: PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR,
    formats: PFN_vkGetPhysicalDeviceSurfaceFormatsKHR,
    modes: PFN_vkGetPhysicalDeviceSurfacePresentModesKHR,
    destroy_surface: PFN_vkDestroySurfaceKHR,
    instance: VkInstance,
    create_swapchain: PFN_vkCreateSwapchainKHR,
    destroy_swapchain: PFN_vkDestroySwapchainKHR,
    get_images: PFN_vkGetSwapchainImagesKHR,
    acquire: PFN_vkAcquireNextImageKHR,
    present: PFN_vkQueuePresentKHR,
    create_semaphore: PFN_vkCreateSemaphore,
    destroy_semaphore: PFN_vkDestroySemaphore,
    wait_idle: PFN_vkDeviceWaitIdle,
}

fn client_size(window: HWND) -> (u32, u32) {
    let mut rect = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    unsafe { GetClientRect(window, &mut rect) };
    ((rect.right - rect.left).max(0) as u32, (rect.bottom - rect.top).max(0) as u32)
}

impl Presenter {
    /// What it presents with, if the GPU can show on this window from `family`
    #[allow(clippy::too_many_arguments)]
    unsafe fn new(
        find_instance: &dyn Fn(&CStr) -> PFN_vkVoidFunction,
        find_device: &dyn Fn(&CStr) -> PFN_vkVoidFunction,
        instance: VkInstance,
        physical: VkPhysicalDevice,
        device: VkDevice,
        family: u32,
        queue: VkQueue,
        window: HWND,
    ) -> Result<Presenter, String> {
        unsafe {
            let create_surface = load!(find_instance, c"vkCreateWin32SurfaceKHR", CreateWin32Surface);
            let support = load!(find_instance, c"vkGetPhysicalDeviceSurfaceSupportKHR", PFN_vkGetPhysicalDeviceSurfaceSupportKHR);
            let destroy_surface = load!(find_instance, c"vkDestroySurfaceKHR", PFN_vkDestroySurfaceKHR);
            let info = Win32SurfaceCreateInfo { s_type: VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR, next: ptr::null(), flags: 0, instance: GetModuleHandleW(ptr::null()), window };
            let mut surface = 0;
            let result = create_surface(instance, &info, ptr::null(), &mut surface);
            if result != VK_SUCCESS {
                return Err(format!("vkCreateWin32SurfaceKHR: {result}"));
            }
            let mut supported = 0;
            if support(physical, family, surface, &mut supported) != VK_SUCCESS || supported == 0 {
                destroy_surface(instance, surface, ptr::null());
                return Err("its compute queue can't show on the window".to_string());
            }
            Ok(Presenter {
                window,
                physical,
                device,
                queue,
                surface,
                swapchain: 0,
                images: Vec::new(),
                extent: (0, 0),
                acquired: Vec::new(),
                rendered: Vec::new(),
                next: 0,
                stale: true,
                capabilities: load!(find_instance, c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR", PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR),
                formats: load!(find_instance, c"vkGetPhysicalDeviceSurfaceFormatsKHR", PFN_vkGetPhysicalDeviceSurfaceFormatsKHR),
                modes: load!(find_instance, c"vkGetPhysicalDeviceSurfacePresentModesKHR", PFN_vkGetPhysicalDeviceSurfacePresentModesKHR),
                destroy_surface,
                instance,
                create_swapchain: load!(find_device, c"vkCreateSwapchainKHR", PFN_vkCreateSwapchainKHR),
                destroy_swapchain: load!(find_device, c"vkDestroySwapchainKHR", PFN_vkDestroySwapchainKHR),
                get_images: load!(find_device, c"vkGetSwapchainImagesKHR", PFN_vkGetSwapchainImagesKHR),
                acquire: load!(find_device, c"vkAcquireNextImageKHR", PFN_vkAcquireNextImageKHR),
                present: load!(find_device, c"vkQueuePresentKHR", PFN_vkQueuePresentKHR),
                create_semaphore: load!(find_device, c"vkCreateSemaphore", PFN_vkCreateSemaphore),
                destroy_semaphore: load!(find_device, c"vkDestroySemaphore", PFN_vkDestroySemaphore),
                wait_idle: load!(find_device, c"vkDeviceWaitIdle", PFN_vkDeviceWaitIdle),
            })
        }
    }

    fn drop_semaphores(&mut self) {
        for semaphore in self.acquired.drain(..).chain(self.rendered.drain(..)) {
            unsafe { (self.destroy_semaphore)(self.device, semaphore, ptr::null()) };
        }
    }

    /// A swapchain the window's size, made again whenever that changes. False while the window has no size.
    unsafe fn ready(&mut self) -> Result<bool, String> {
        unsafe {
            let size = client_size(self.window);
            if size.0 == 0 || size.1 == 0 {
                return Ok(false);
            }
            if !self.stale && self.swapchain != 0 && size == self.extent {
                return Ok(true);
            }
            (self.wait_idle)(self.device);
            let mut caps: VkSurfaceCapabilitiesKHR = mem::zeroed();
            let result = (self.capabilities)(self.physical, self.surface, &mut caps);
            if result != VK_SUCCESS {
                return Err(format!("the window's capabilities: {result}"));
            }
            if caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT == 0 {
                return Err("the window's images can't be copied into".to_string());
            }
            let extent = if caps.currentExtent.width != u32::MAX { (caps.currentExtent.width, caps.currentExtent.height) } else { size };
            if extent.0 == 0 || extent.1 == 0 {
                return Ok(false);
            }
            let mut count = 0;
            (self.formats)(self.physical, self.surface, &mut count, ptr::null_mut());
            let mut formats = vec![mem::zeroed::<VkSurfaceFormatKHR>(); count as usize];
            (self.formats)(self.physical, self.surface, &mut count, formats.as_mut_ptr());
            // The pictures' bytes are already in the window's colours, so a format that doesn't convert them
            let format = formats.iter().take(count as usize).find(|format| format.format == VK_FORMAT_B8G8R8A8_UNORM).or(formats.first()).copied().ok_or("the window offers no format")?;
            let mut count = 0;
            (self.modes)(self.physical, self.surface, &mut count, ptr::null_mut());
            let mut modes = vec![0; count as usize];
            (self.modes)(self.physical, self.surface, &mut count, modes.as_mut_ptr());
            // No waiting for the display: frames are paced on the way here
            let mode = [VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR].into_iter().find(|mode| modes.contains(mode)).unwrap_or(VK_PRESENT_MODE_FIFO_KHR);
            let composite = [VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR]
                .into_iter()
                .find(|bit| caps.supportedCompositeAlpha & bit != 0)
                .ok_or("the window takes no alpha mode")?;
            let mut images = caps.minImageCount + 1;
            if caps.maxImageCount != 0 {
                images = images.min(caps.maxImageCount);
            }
            let old = self.swapchain;
            let info = VkSwapchainCreateInfoKHR {
                sType: VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
                pNext: ptr::null(),
                flags: 0,
                surface: self.surface,
                minImageCount: images,
                imageFormat: format.format,
                imageColorSpace: format.colorSpace,
                imageExtent: VkExtent2D { width: extent.0, height: extent.1 },
                imageArrayLayers: 1,
                imageUsage: VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                imageSharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: ptr::null(),
                preTransform: caps.currentTransform,
                compositeAlpha: composite,
                presentMode: mode,
                clipped: 1,
                oldSwapchain: old,
            };
            let mut swapchain = 0;
            let result = (self.create_swapchain)(self.device, &info, ptr::null(), &mut swapchain);
            if old != 0 {
                (self.destroy_swapchain)(self.device, old, ptr::null());
            }
            self.swapchain = 0;
            if result != VK_SUCCESS {
                return Err(format!("vkCreateSwapchainKHR: {result}"));
            }
            self.swapchain = swapchain;
            let mut count = 0;
            (self.get_images)(self.device, swapchain, &mut count, ptr::null_mut());
            self.images = vec![0; count as usize];
            (self.get_images)(self.device, swapchain, &mut count, self.images.as_mut_ptr());
            self.drop_semaphores();
            let semaphore_info = VkSemaphoreCreateInfo { sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, pNext: ptr::null(), flags: 0 };
            for _ in 0..(count as usize * 2 + 1) {
                let mut semaphore = 0;
                let result = (self.create_semaphore)(self.device, &semaphore_info, ptr::null(), &mut semaphore);
                if result != VK_SUCCESS {
                    return Err(format!("vkCreateSemaphore: {result}"));
                }
                if self.rendered.len() < count as usize {
                    self.rendered.push(semaphore);
                } else {
                    self.acquired.push(semaphore);
                }
            }
            self.extent = extent;
            self.next = 0;
            self.stale = false;
            Ok(true)
        }
    }

    /// The next image to write a picture onto: its index, and the target
    unsafe fn take(&mut self) -> Result<(u32, Target<'static>), String> {
        unsafe {
            let acquired = self.acquired[self.next % self.acquired.len()];
            self.next += 1;
            let mut index = 0;
            let result = (self.acquire)(self.device, self.swapchain, ACQUIRE_WAIT, acquired, 0, &mut index);
            if result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR {
                self.stale = true;
                return Err(format!("vkAcquireNextImageKHR: {result}"));
            }
            if result == VK_SUBOPTIMAL_KHR {
                self.stale = true;
            }
            let target = Target::Image { image: self.images[index as usize], extent: self.extent, wait: acquired, signal: self.rendered[index as usize] };
            Ok((index, target))
        }
    }

    unsafe fn show(&mut self, index: u32) -> Result<(), String> {
        unsafe {
            let info = VkPresentInfoKHR {
                sType: VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                pNext: ptr::null(),
                waitSemaphoreCount: 1,
                pWaitSemaphores: &self.rendered[index as usize],
                swapchainCount: 1,
                pSwapchains: &self.swapchain,
                pImageIndices: &index,
                pResults: ptr::null_mut(),
            };
            let result = (self.present)(self.queue, &info);
            if result == VK_SUBOPTIMAL_KHR || result == VK_ERROR_OUT_OF_DATE_KHR {
                self.stale = true;
                return Ok(());
            }
            if result != VK_SUCCESS {
                return Err(format!("vkQueuePresentKHR: {result}"));
            }
            Ok(())
        }
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        unsafe {
            (self.wait_idle)(self.device);
            self.drop_semaphores();
            if self.swapchain != 0 {
                (self.destroy_swapchain)(self.device, self.swapchain, ptr::null());
            }
            (self.destroy_surface)(self.instance, self.surface, ptr::null());
        }
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// A registry key, closed when dropped
struct Key(HKEY);

impl Key {
    fn open(parent: HKEY, path: &str) -> Option<Key> {
        let mut key = ptr::null_mut();
        let path = wide(path);
        (unsafe { RegOpenKeyExW(parent, path.as_ptr(), 0, KEY_READ, &mut key) } == ERROR_SUCCESS).then_some(Key(key))
    }

    fn subkeys(&self) -> Vec<String> {
        let mut names = Vec::new();
        for index in 0.. {
            let mut name = [0u16; 256];
            let mut length = name.len() as u32;
            let found = unsafe { RegEnumKeyExW(self.0, index, name.as_mut_ptr(), &mut length, ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()) };
            if found != ERROR_SUCCESS {
                break;
            }
            names.push(String::from_utf16_lossy(&name[..length as usize]));
        }
        names
    }

    /// A value of text, or of several, as paths
    fn paths(&self, name: &str) -> Vec<PathBuf> {
        let name = wide(name);
        let mut size = 0u32;
        let kinds = RRF_RT_REG_SZ | RRF_RT_REG_MULTI_SZ;
        if unsafe { RegGetValueW(self.0, ptr::null(), name.as_ptr(), kinds, ptr::null_mut(), ptr::null_mut(), &mut size) } != ERROR_SUCCESS {
            return Vec::new();
        }
        let mut text = vec![0u16; size as usize / 2 + 1];
        if unsafe { RegGetValueW(self.0, ptr::null(), name.as_ptr(), kinds, ptr::null_mut(), text.as_mut_ptr().cast(), &mut size) } != ERROR_SUCCESS {
            return Vec::new();
        }
        text.split(|&unit| unit == 0).filter(|part| !part.is_empty()).map(|part| PathBuf::from(OsString::from_wide(part))).collect()
    }

    /// The names of the values that are 0, as Khronos' driver list marks the ones in use
    fn enabled_values(&self) -> Vec<PathBuf> {
        let mut found = Vec::new();
        for index in 0.. {
            let mut name = [0u16; 1024];
            let mut length = name.len() as u32;
            let (mut kind, mut data, mut size) = (0u32, 0u32, 4u32);
            let result = unsafe { RegEnumValueW(self.0, index, name.as_mut_ptr(), &mut length, ptr::null(), &mut kind, (&raw mut data).cast(), &mut size) };
            if result != ERROR_SUCCESS {
                break;
            }
            let _ = RRF_RT_REG_DWORD;
            if kind == 4 && data == 0 {
                found.push(PathBuf::from(OsString::from_wide(&name[..length as usize])));
            }
        }
        found
    }
}

impl Drop for Key {
    fn drop(&mut self) {
        unsafe { RegCloseKey(self.0) };
    }
}

/// The manifests of the computer's Vulkan drivers, the display adapters' first
fn manifests() -> Vec<PathBuf> {
    let mut found = Vec::new();
    if let Some(class) = Key::open(HKEY_LOCAL_MACHINE, DISPLAY_CLASS) {
        for adapter in class.subkeys() {
            if let Some(key) = Key::open(class.0, &adapter) {
                found.extend(key.paths("VulkanDriverName"));
            }
        }
    }
    if let Some(key) = Key::open(HKEY_LOCAL_MACHINE, KHRONOS_DRIVERS) {
        found.extend(key.enabled_values());
    }
    found
}

/// The driver library a manifest names, relative to the manifest where it's written that way
fn library_of(manifest: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(manifest).ok()?;
    let icd = text.find("\"ICD\"")?;
    let rest = &text[icd..];
    let key = rest.find("\"library_path\"")?;
    let rest = &rest[key + "\"library_path\"".len()..];
    let open = rest.find('"')?;
    let rest = &rest[open + 1..];
    let close = rest.find('"')?;
    let path = rest[..close].replace("\\\\", "\\");
    let path = PathBuf::from(path);
    Some(if path.is_absolute() { path } else { manifest.parent()?.join(path) })
}

/// This driver's own file, which isn't the GPU's
fn ours(library: &Path) -> bool {
    library.file_name().is_some_and(|name| name.to_string_lossy().to_ascii_lowercase().starts_with("nectar_vk"))
}

/// The computer's own GPU, opened for decoding video, with the decoder on it
pub(crate) struct LocalDecoder {
    decoder: GpuDecoder,
    /// Showing the pictures on the window, where the GPU can
    presenter: Option<Presenter>,
    instance: VkInstance,
    device: VkDevice,
    destroy_device: PFN_vkDestroyDevice,
    destroy_instance: PFN_vkDestroyInstance,
    pub name: String,
}

impl LocalDecoder {
    /// A decoder for frames of this size on the first of the computer's GPUs that decodes H.264, showing them on
    /// `window` itself where it can
    pub(crate) fn open(width: u32, height: u32, window: HWND) -> Result<LocalDecoder, String> {
        let mut tried = Vec::new();
        for manifest in manifests() {
            let Some(library) = library_of(&manifest) else { continue };
            if ours(&library) {
                continue;
            }
            match unsafe { Self::open_driver(&library, width, height, window) } {
                Ok(decoder) => return Ok(decoder),
                Err(error) => tried.push(format!("{}: {error}", library.display())),
            }
        }
        Err(if tried.is_empty() { "no Vulkan driver of this computer's own GPUs".to_string() } else { tried.join("; ") })
    }

    unsafe fn open_driver(library: &Path, width: u32, height: u32, window: HWND) -> Result<LocalDecoder, String> {
        unsafe {
            let path: Vec<u16> = library.as_os_str().encode_wide().chain([0]).collect();
            // Never let go: a driver may keep threads of its own
            let module = LoadLibraryExW(path.as_ptr(), ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH);
            if module.is_null() {
                return Err("it doesn't load".to_string());
            }
            if let Some(negotiate) = GetProcAddress(module, c"vk_icdNegotiateLoaderICDInterfaceVersion".as_ptr().cast()) {
                let negotiate: NegotiateVersion = mem::transmute(negotiate);
                let mut version = 5u32;
                if negotiate(&mut version) != VK_SUCCESS || version < 2 {
                    return Err("it won't talk to a loader of this version".to_string());
                }
            }
            let gipa = GetProcAddress(module, c"vk_icdGetInstanceProcAddr".as_ptr().cast()).ok_or("it isn't a Vulkan driver")?;
            let gipa: PFN_vkGetInstanceProcAddr = mem::transmute(gipa);
            let lookup = |instance: VkInstance, name: &CStr| gipa(instance, name.as_ptr());
            macro_rules! function {
                ($instance:expr, $name:literal, $pfn:ty) => {
                    mem::transmute::<PFN_vkVoidFunction, Option<$pfn>>(lookup($instance, $name)).ok_or(concat!("no ", stringify!($name)))?
                };
            }
            let create_instance = function!(ptr::null_mut(), c"vkCreateInstance", PFN_vkCreateInstance);
            let application = VkApplicationInfo {
                sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                pNext: ptr::null(),
                pApplicationName: c"Nectar".as_ptr(),
                applicationVersion: 1,
                pEngineName: ptr::null(),
                engineVersion: 0,
                apiVersion: make_api_version(0, 1, 3, 0),
            };
            // Showing on a window, where the driver can
            let enumerate_extensions = function!(ptr::null_mut(), c"vkEnumerateInstanceExtensionProperties", PFN_vkEnumerateInstanceExtensionProperties);
            let mut count = 0;
            enumerate_extensions(ptr::null(), &mut count, ptr::null_mut());
            let mut offered = vec![mem::zeroed::<VkExtensionProperties>(); count as usize];
            enumerate_extensions(ptr::null(), &mut count, offered.as_mut_ptr());
            let has = |name: &CStr| offered.iter().take(count as usize).any(|extension| CStr::from_ptr(extension.extensionName.as_ptr()) == name);
            let surfaces = has(c"VK_KHR_surface") && has(c"VK_KHR_win32_surface");
            let surface_extensions = [c"VK_KHR_surface".as_ptr(), c"VK_KHR_win32_surface".as_ptr()];
            let instance_info = VkInstanceCreateInfo {
                sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                pApplicationInfo: &application,
                enabledLayerCount: 0,
                ppEnabledLayerNames: ptr::null(),
                enabledExtensionCount: if surfaces { 2 } else { 0 },
                ppEnabledExtensionNames: surface_extensions.as_ptr(),
            };
            let mut instance = ptr::null_mut();
            let result = create_instance(&instance_info, ptr::null(), &mut instance);
            if result != VK_SUCCESS {
                return Err(format!("vkCreateInstance: {result}"));
            }
            let destroy_instance = function!(instance, c"vkDestroyInstance", PFN_vkDestroyInstance);
            let opened = (|| -> Result<LocalDecoder, String> {
                let find_instance = |name: &CStr| gipa(instance, name.as_ptr());
                let enumerate = function!(instance, c"vkEnumeratePhysicalDevices", PFN_vkEnumeratePhysicalDevices);
                let properties = function!(instance, c"vkGetPhysicalDeviceProperties", PFN_vkGetPhysicalDeviceProperties);
                let create_device = function!(instance, c"vkCreateDevice", PFN_vkCreateDevice);
                let device_extensions = function!(instance, c"vkEnumerateDeviceExtensionProperties", PFN_vkEnumerateDeviceExtensionProperties);
                let queue_families = function!(instance, c"vkGetPhysicalDeviceQueueFamilyProperties", PFN_vkGetPhysicalDeviceQueueFamilyProperties);
                let gdpa = function!(instance, c"vkGetDeviceProcAddr", PFN_vkGetDeviceProcAddr);
                let mut count = 0;
                enumerate(instance, &mut count, ptr::null_mut());
                let mut physicals = vec![ptr::null_mut(); count as usize];
                enumerate(instance, &mut count, physicals.as_mut_ptr());
                let mut last_error = "none of its GPUs decodes H.264 with Vulkan Video".to_string();
                for &physical in physicals.iter().take(count as usize) {
                    let Some((decode, compute)) = decode_families(&find_instance, physical) else { continue };
                    let mut described: VkPhysicalDeviceProperties = mem::zeroed();
                    properties(physical, &mut described);
                    let name = CStr::from_ptr(described.deviceName.as_ptr()).to_string_lossy().into_owned();
                    let priority = 1.0f32;
                    let queue = |family: u32| VkDeviceQueueCreateInfo {
                        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                        pNext: ptr::null(),
                        flags: 0,
                        queueFamilyIndex: family,
                        queueCount: 1,
                        pQueuePriorities: &priority,
                    };
                    let queues = [queue(decode), queue(compute)];
                    let mut extensions: Vec<*const c_char> = video_decode_vk::DEVICE_EXTENSIONS.iter().map(|name| name.as_ptr()).collect();
                    // Blitting the pictures onto the window needs a graphics queue
                    let mut count = 0;
                    queue_families(physical, &mut count, ptr::null_mut());
                    let mut families = vec![mem::zeroed::<VkQueueFamilyProperties>(); count as usize];
                    queue_families(physical, &mut count, families.as_mut_ptr());
                    let graphics = families.get(compute as usize).is_some_and(|family| family.queueFlags & VK_QUEUE_GRAPHICS_BIT != 0);
                    let mut count = 0;
                    device_extensions(physical, ptr::null(), &mut count, ptr::null_mut());
                    let mut offered = vec![mem::zeroed::<VkExtensionProperties>(); count as usize];
                    device_extensions(physical, ptr::null(), &mut count, offered.as_mut_ptr());
                    let swapchain = offered.iter().take(count as usize).any(|extension| CStr::from_ptr(extension.extensionName.as_ptr()) == c"VK_KHR_swapchain");
                    let showing = surfaces && graphics && swapchain && !window.is_null();
                    if showing {
                        extensions.push(c"VK_KHR_swapchain".as_ptr());
                    }
                    let device_info = VkDeviceCreateInfo {
                        sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                        pNext: ptr::null(),
                        flags: 0,
                        queueCreateInfoCount: if decode == compute { 1 } else { 2 },
                        pQueueCreateInfos: queues.as_ptr(),
                        enabledLayerCount: 0,
                        ppEnabledLayerNames: ptr::null(),
                        enabledExtensionCount: extensions.len() as u32,
                        ppEnabledExtensionNames: extensions.as_ptr(),
                        pEnabledFeatures: ptr::null(),
                    };
                    let mut device = ptr::null_mut();
                    let result = create_device(physical, &device_info, ptr::null(), &mut device);
                    if result != VK_SUCCESS {
                        last_error = format!("{name}: vkCreateDevice {result}");
                        continue;
                    }
                    let find_device = |name: &CStr| gdpa(device, name.as_ptr());
                    let get_queue = mem::transmute::<PFN_vkVoidFunction, Option<PFN_vkGetDeviceQueue>>(find_device(c"vkGetDeviceQueue")).ok_or("no vkGetDeviceQueue")?;
                    let destroy_device = mem::transmute::<PFN_vkVoidFunction, Option<PFN_vkDestroyDevice>>(find_device(c"vkDestroyDevice")).ok_or("no vkDestroyDevice")?;
                    let (mut decode_queue, mut compute_queue) = (ptr::null_mut(), ptr::null_mut());
                    get_queue(device, decode, 0, &mut decode_queue);
                    get_queue(device, compute, 0, &mut compute_queue);
                    match GpuDecoder::new(&find_instance, &find_device, physical, device, (decode, decode_queue), (compute, compute_queue), width, height) {
                        Ok(decoder) => {
                            let presenter = if showing {
                                match Presenter::new(&find_instance, &find_device, instance, physical, device, compute, compute_queue, window) {
                                    Ok(presenter) => Some(presenter),
                                    Err(error) => {
                                        crate::log(&format!("{name} decodes frames, and GDI shows them, as it can't itself: {error}"));
                                        None
                                    }
                                }
                            } else {
                                None
                            };
                            return Ok(LocalDecoder { decoder, presenter, instance, device, destroy_device, destroy_instance, name });
                        }
                        Err(error) => {
                            destroy_device(device, ptr::null());
                            last_error = format!("{name}: {error}");
                        }
                    }
                }
                Err(last_error)
            })();
            if opened.is_err() {
                destroy_instance(instance, ptr::null());
            }
            opened
        }
    }

    /// Decodes a frame and shows it on the window itself, where it can. Returns whether a picture came out
    /// and whether it's on the window; one that came out but isn't is in `out`, for GDI to draw.
    pub(crate) fn show(&mut self, frame: &[u8], out: &mut [u8]) -> Result<(bool, bool), String> {
        let Some(presenter) = self.presenter.as_mut() else { return Ok((self.decoder.decode(frame, out)?, false)) };
        unsafe {
            if !presenter.ready()? {
                return Ok((self.decoder.decode(frame, out)?, false));
            }
            let mut taken = None;
            let decoded = self.decoder.decode_to(frame, || {
                let (index, target) = presenter.take()?;
                taken = Some(index);
                Ok(target)
            });
            match (decoded, taken) {
                (Ok(picture), Some(index)) => {
                    presenter.show(index)?;
                    Ok((picture, true))
                }
                (Ok(picture), None) => Ok((picture, false)),
                (Err(error), _) => {
                    // Its semaphores may be left waiting: all of it is made again
                    presenter.stale = true;
                    Err(error)
                }
            }
        }
    }

    /// Whether it shows its pictures on the window itself
    pub(crate) fn on_window(&self) -> bool {
        self.presenter.is_some()
    }

    /// The time decoding has taken, from asking to having the picture
    pub(crate) fn decoding(&self) -> Duration {
        self.decoder.decoding + self.decoder.colours
    }
}

// Its handles are only used by one thread at a time: the drawing thread, or whoever parks it
unsafe impl Send for LocalDecoder {}

impl Drop for LocalDecoder {
    fn drop(&mut self) {
        unsafe {
            // Its swapchain before the device
            drop(self.presenter.take());
            self.decoder.destroy();
            (self.destroy_device)(self.device, ptr::null());
            (self.destroy_instance)(self.instance, ptr::null());
        }
    }
}
