//! Frames from H.264 back into pictures on the borrower's own GPU, with Vulkan Video, for a borrower
//! whose card can: the decoding and the colours both happen there, and the CPU only copies the picture
//! out. video_decode.rs does the same on the CPU, with Media Foundation, and stays for every borrower
//! whose GPU can't.
//!
//! Vulkan's decoding leaves reading the stream's parameter sets and picture order to the program, which
//! h264_parse.rs does, for the kind of stream video_encode.rs writes: one slice a picture, each coded
//! against the one before. Two layers of one image keep the pictures: the one being decoded, and the
//! one before it, which the next is decoded against. The card writes the picture where it keeps it
//! ("DPB and output coincide"), which every desktop vendor's driver offers; one that doesn't is refused.
//!
//! A frame takes two submissions: decoding and copying the picture out on the decoding queue, then the
//! colours on a compute queue (to_bgra_shader in video_shader.rs), which waits for it by a semaphore.

use std::ffi::CStr;
use std::time::{Duration, Instant};
use std::{mem, ptr};

use nectar_vk_sys::*;

use crate::h264::{
    DECODE_PICTURE_IDR, DECODE_PICTURE_IS_INTRA, DECODE_PICTURE_IS_REFERENCE, StdVideoDecodeH264PictureInfo, StdVideoDecodeH264ReferenceInfo,
    StdVideoH264PictureParameterSet, StdVideoH264SequenceParameterSet, VkVideoDecodeH264CapabilitiesKHR, VkVideoDecodeH264DpbSlotInfoKHR,
    VkVideoDecodeH264PictureInfoKHR, VkVideoDecodeH264ProfileInfoKHR, VkVideoDecodeH264SessionParametersAddInfoKHR,
    VkVideoDecodeH264SessionParametersCreateInfoKHR, PROFILE_HIGH,
};
use crate::h264_parse::{Picture, Reader};
use crate::video_encode::Lookup;
use crate::video_shader::{self, TO_BGRA_PUSH_BYTES};

/// What the device has to be created with
pub const DEVICE_EXTENSIONS: [&CStr; 4] = [c"VK_KHR_synchronization2", c"VK_KHR_video_queue", c"VK_KHR_video_decode_queue", c"VK_KHR_video_decode_h264"];

const HOST_VISIBLE: u32 = 0x2;
const HOST_COHERENT: u32 = 0x4;
const HOST_CACHED: u32 = 0x8;
const DEVICE_LOCAL: u32 = 0x1;
const NV12: VkFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
const FRAME_WAIT: u64 = 2_000_000_000;
/// The room the stream's bytes have to begin with; a frame larger than this makes more
const FIRST_BITSTREAM: u64 = 1 << 20;

macro_rules! calls {
    ($kind:ident { $($name:ident: $pfn:ty,)* }) => {
        #[allow(non_snake_case)]
        struct $kind {
            $($name: $pfn,)*
        }

        impl $kind {
            unsafe fn load(find: Lookup) -> Result<Self, String> {
                Ok(Self {
                    $($name: unsafe { mem::transmute::<PFN_vkVoidFunction, Option<$pfn>>(find(CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()).unwrap())) }
                        .ok_or_else(|| format!("no {}", stringify!($name)))?,)*
                })
            }
        }
    };
}

calls!(InstanceCalls {
    vkGetPhysicalDeviceProperties: PFN_vkGetPhysicalDeviceProperties,
    vkGetPhysicalDeviceQueueFamilyProperties: PFN_vkGetPhysicalDeviceQueueFamilyProperties,
    vkGetPhysicalDeviceMemoryProperties: PFN_vkGetPhysicalDeviceMemoryProperties,
    vkGetPhysicalDeviceVideoCapabilitiesKHR: PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR,
    vkGetPhysicalDeviceVideoFormatPropertiesKHR: PFN_vkGetPhysicalDeviceVideoFormatPropertiesKHR,
});

calls!(Calls {
    vkCreateVideoSessionKHR: PFN_vkCreateVideoSessionKHR,
    vkDestroyVideoSessionKHR: PFN_vkDestroyVideoSessionKHR,
    vkGetVideoSessionMemoryRequirementsKHR: PFN_vkGetVideoSessionMemoryRequirementsKHR,
    vkBindVideoSessionMemoryKHR: PFN_vkBindVideoSessionMemoryKHR,
    vkCreateVideoSessionParametersKHR: PFN_vkCreateVideoSessionParametersKHR,
    vkDestroyVideoSessionParametersKHR: PFN_vkDestroyVideoSessionParametersKHR,
    vkCmdBeginVideoCodingKHR: PFN_vkCmdBeginVideoCodingKHR,
    vkCmdControlVideoCodingKHR: PFN_vkCmdControlVideoCodingKHR,
    vkCmdDecodeVideoKHR: PFN_vkCmdDecodeVideoKHR,
    vkCmdEndVideoCodingKHR: PFN_vkCmdEndVideoCodingKHR,
    vkCreateImage: PFN_vkCreateImage,
    vkDestroyImage: PFN_vkDestroyImage,
    vkGetImageMemoryRequirements: PFN_vkGetImageMemoryRequirements,
    vkBindImageMemory: PFN_vkBindImageMemory,
    vkCreateImageView: PFN_vkCreateImageView,
    vkDestroyImageView: PFN_vkDestroyImageView,
    vkCreateBuffer: PFN_vkCreateBuffer,
    vkDestroyBuffer: PFN_vkDestroyBuffer,
    vkGetBufferMemoryRequirements: PFN_vkGetBufferMemoryRequirements,
    vkBindBufferMemory: PFN_vkBindBufferMemory,
    vkAllocateMemory: PFN_vkAllocateMemory,
    vkFreeMemory: PFN_vkFreeMemory,
    vkMapMemory: PFN_vkMapMemory,
    vkCreateCommandPool: PFN_vkCreateCommandPool,
    vkDestroyCommandPool: PFN_vkDestroyCommandPool,
    vkAllocateCommandBuffers: PFN_vkAllocateCommandBuffers,
    vkResetCommandPool: PFN_vkResetCommandPool,
    vkBeginCommandBuffer: PFN_vkBeginCommandBuffer,
    vkEndCommandBuffer: PFN_vkEndCommandBuffer,
    vkCmdPipelineBarrier: PFN_vkCmdPipelineBarrier,
    vkCmdCopyImageToBuffer: PFN_vkCmdCopyImageToBuffer,
    vkCmdCopyBuffer: PFN_vkCmdCopyBuffer,
    vkCmdCopyBufferToImage: PFN_vkCmdCopyBufferToImage,
    vkCmdBlitImage: PFN_vkCmdBlitImage,
    vkCmdBindPipeline: PFN_vkCmdBindPipeline,
    vkCmdBindDescriptorSets: PFN_vkCmdBindDescriptorSets,
    vkCmdPushConstants: PFN_vkCmdPushConstants,
    vkCmdDispatch: PFN_vkCmdDispatch,
    vkCreateShaderModule: PFN_vkCreateShaderModule,
    vkDestroyShaderModule: PFN_vkDestroyShaderModule,
    vkCreateDescriptorSetLayout: PFN_vkCreateDescriptorSetLayout,
    vkDestroyDescriptorSetLayout: PFN_vkDestroyDescriptorSetLayout,
    vkCreatePipelineLayout: PFN_vkCreatePipelineLayout,
    vkDestroyPipelineLayout: PFN_vkDestroyPipelineLayout,
    vkCreateComputePipelines: PFN_vkCreateComputePipelines,
    vkDestroyPipeline: PFN_vkDestroyPipeline,
    vkCreateDescriptorPool: PFN_vkCreateDescriptorPool,
    vkDestroyDescriptorPool: PFN_vkDestroyDescriptorPool,
    vkAllocateDescriptorSets: PFN_vkAllocateDescriptorSets,
    vkUpdateDescriptorSets: PFN_vkUpdateDescriptorSets,
    vkCreateSemaphore: PFN_vkCreateSemaphore,
    vkDestroySemaphore: PFN_vkDestroySemaphore,
    vkCreateFence: PFN_vkCreateFence,
    vkDestroyFence: PFN_vkDestroyFence,
    vkWaitForFences: PFN_vkWaitForFences,
    vkResetFences: PFN_vkResetFences,
    vkQueueSubmit: PFN_vkQueueSubmit,
    vkCreateQueryPool: PFN_vkCreateQueryPool,
    vkDestroyQueryPool: PFN_vkDestroyQueryPool,
    vkCmdResetQueryPool: PFN_vkCmdResetQueryPool,
    vkCmdWriteTimestamp: PFN_vkCmdWriteTimestamp,
    vkGetQueryPoolResults: PFN_vkGetQueryPoolResults,
});

/// Where a decoded picture goes
pub enum Target<'a> {
    /// Into the CPU's memory, 4 bytes a pixel, blue first, `width` by `height`
    Host(&'a mut [u8]),
    /// Onto an image of a swapchain of this device, stretched to its size: the colours are written once
    /// `wait` is signalled, `signal` is signalled once they're written, and the image is left ready to present
    Image { image: VkImage, extent: (u32, u32), wait: VkSemaphore, signal: VkSemaphore },
}

fn check(what: &str, result: VkResult) -> Result<(), String> {
    if result < 0 { Err(format!("{what}: VkResult {result}")) } else { Ok(()) }
}

/// The kind of video, which every object made for it is told the same way; its parts point at each other
struct Profile {
    h264: VkVideoDecodeH264ProfileInfoKHR,
    profile: VkVideoProfileInfoKHR,
    list: VkVideoProfileListInfoKHR,
}

impl Profile {
    fn new() -> Box<Self> {
        let mut profile = Box::new(Profile {
            h264: VkVideoDecodeH264ProfileInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
                pNext: ptr::null(),
                stdProfileIdc: PROFILE_HIGH,
                pictureLayout: VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR,
            },
            profile: VkVideoProfileInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
                pNext: ptr::null(),
                videoCodecOperation: VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
                chromaSubsampling: VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                lumaBitDepth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                chromaBitDepth: VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
            },
            list: VkVideoProfileListInfoKHR { sType: VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR, pNext: ptr::null(), profileCount: 1, pProfiles: ptr::null() },
        });
        profile.profile.pNext = (&raw const profile.h264).cast();
        profile.list.pProfiles = &raw const profile.profile;
        profile
    }
}

struct Capabilities {
    video: VkVideoCapabilitiesKHR,
    decode: VkVideoDecodeCapabilitiesKHR,
    h264: VkVideoDecodeH264CapabilitiesKHR,
}

unsafe fn capabilities(calls: &InstanceCalls, physical: VkPhysicalDevice, profile: &Profile) -> Result<Box<Capabilities>, String> {
    unsafe {
        let mut all: Box<Capabilities> = Box::new(mem::zeroed());
        all.h264.sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR;
        all.decode.sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR;
        all.decode.pNext = (&raw mut all.h264).cast();
        all.video.sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR;
        all.video.pNext = (&raw mut all.decode).cast();
        check("the GPU doesn't decode H.264", (calls.vkGetPhysicalDeviceVideoCapabilitiesKHR)(physical, &profile.profile, &mut all.video))?;
        Ok(all)
    }
}

/// The queue family that decodes H.264, and one that computes, on this GPU, if it has both
///
/// # Safety
/// `find_instance` gives the functions of the instance `physical` belongs to.
pub unsafe fn decode_families(find_instance: Lookup, physical: VkPhysicalDevice) -> Option<(u32, u32)> {
    unsafe {
        let calls = InstanceCalls::load(find_instance).ok()?;
        let mut count = 0;
        (calls.vkGetPhysicalDeviceQueueFamilyProperties)(physical, &mut count, ptr::null_mut());
        let mut families: Vec<VkQueueFamilyProperties> = vec![mem::zeroed(); count as usize];
        (calls.vkGetPhysicalDeviceQueueFamilyProperties)(physical, &mut count, families.as_mut_ptr());
        let families = &families[..count as usize];
        let decode = families.iter().position(|family| family.queueFlags & VK_QUEUE_VIDEO_DECODE_BIT_KHR != 0 && family.queueCount > 0)?;
        let compute = families.iter().position(|family| family.queueFlags & VK_QUEUE_COMPUTE_BIT != 0 && family.queueCount > 0)?;
        let caps = capabilities(&calls, physical, &Profile::new()).ok()?;
        (caps.decode.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR != 0).then_some((decode as u32, compute as u32))
    }
}

/// What's made once the stream's size is known, and made again if it changes
#[derive(Default)]
struct Session {
    coded: (u32, u32),
    session: VkVideoSessionKHR,
    memory: Vec<VkDeviceMemory>,
    parameters: VkVideoSessionParametersKHR,
    pictures: VkImage,
    pictures_memory: VkDeviceMemory,
    views: [VkImageView; 2],
    /// The NV12 of the picture decoded last, which both queues use
    nv12: VkBuffer,
    nv12_memory: VkDeviceMemory,
    /// What the session has been told since it was made
    reset: bool,
}

pub struct GpuDecoder {
    instance: InstanceCalls,
    calls: Calls,
    physical: VkPhysicalDevice,
    device: VkDevice,
    families: [u32; 2],
    decode_queue: VkQueue,
    compute_queue: VkQueue,
    profile: Box<Profile>,
    caps: Box<Capabilities>,
    width: u32,
    height: u32,
    reader: Reader,
    session: Option<Session>,
    /// The picture kept to decode the next against: its layer, and what it was
    last: Option<(usize, StdVideoDecodeH264ReferenceInfo)>,
    bitstream: VkBuffer,
    bitstream_memory: VkDeviceMemory,
    bitstream_pointer: *mut u8,
    bitstream_size: u64,
    /// The picture in the window's colours: written by the shader in the GPU's own memory, then copied in one
    /// go to where the CPU reads it. Written straight there, a pixel at a time across PCIe, the colours took
    /// 4 to 15 ms of a 1280x720 frame on an RTX 2070 Super.
    bgra_gpu: VkBuffer,
    bgra_gpu_memory: VkDeviceMemory,
    bgra: VkBuffer,
    bgra_memory: VkDeviceMemory,
    bgra_pointer: *const u8,
    set_layout: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
    descriptor_pool: VkDescriptorPool,
    set: VkDescriptorSet,
    pools: [VkCommandPool; 2],
    commands: [VkCommandBuffer; 2],
    decoded: VkSemaphore,
    fence: VkFence,
    /// A frame is on the GPU and hasn't been seen to finish
    pending: bool,
    /// The picture as an image, for stretching onto a swapchain's, made the first time one's asked for
    picture: Option<(VkImage, VkDeviceMemory)>,
    /// The CPU waits for the decoding before it asks for the colours, rather than the queues waiting on each
    /// other, for finding out which is quicker (NECTAR_GPU_DECODE_CPU_WAIT=1)
    cpu_wait: bool,
    /// How long decoding and copying out took, and the colours, from submitting each to its finishing
    pub decoding: Duration,
    pub colours: Duration,
    /// The GPU's own time over each step, from timestamps: decoding, copying the picture out of where it's
    /// kept, the colours, and copying them to where the CPU reads them
    pub steps: [Duration; 4],
    stamps: VkQueryPool,
    nanoseconds_per_tick: f64,
}

// Its pointers are to memory of its own
unsafe impl Send for GpuDecoder {}

impl GpuDecoder {
    /// A decoder for frames of this size, on a device created with `DEVICE_EXTENSIONS` and a queue of each
    /// of the families `decode_families` gave.
    ///
    /// # Safety
    /// The lookups give the functions of the instance and of the device, and the handles are theirs. The
    /// queues are used by nothing else while a frame is being decoded.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        find_instance: Lookup,
        find_device: Lookup,
        physical: VkPhysicalDevice,
        device: VkDevice,
        (decode_family, decode_queue): (u32, VkQueue),
        (compute_family, compute_queue): (u32, VkQueue),
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        unsafe {
            let instance = InstanceCalls::load(find_instance)?;
            let calls = Calls::load(find_device)?;
            let profile = Profile::new();
            let caps = capabilities(&instance, physical, &profile)?;
            if caps.decode.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR == 0 {
                return Err("the GPU's decoder doesn't write pictures where it keeps them".to_string());
            }
            let mut decoder = GpuDecoder {
                instance,
                calls,
                physical,
                device,
                families: [decode_family, compute_family],
                decode_queue,
                compute_queue,
                profile,
                caps,
                width,
                height,
                reader: Reader::default(),
                session: None,
                last: None,
                bitstream: 0,
                bitstream_memory: 0,
                bitstream_pointer: ptr::null_mut(),
                bitstream_size: 0,
                bgra_gpu: 0,
                bgra_gpu_memory: 0,
                bgra: 0,
                bgra_memory: 0,
                bgra_pointer: ptr::null(),
                set_layout: 0,
                layout: 0,
                pipeline: 0,
                descriptor_pool: 0,
                set: 0,
                pools: [0; 2],
                commands: [ptr::null_mut(); 2],
                decoded: 0,
                fence: 0,
                pending: false,
                picture: None,
                cpu_wait: std::env::var("NECTAR_GPU_DECODE_CPU_WAIT").is_ok_and(|value| value == "1"),
                decoding: Duration::ZERO,
                colours: Duration::ZERO,
                steps: [Duration::ZERO; 4],
                stamps: 0,
                nanoseconds_per_tick: 1.0,
            };
            match decoder.build() {
                Ok(()) => Ok(decoder),
                Err(error) => {
                    decoder.destroy();
                    Err(error)
                }
            }
        }
    }

    unsafe fn memory_type(&self, bits: u32, wanted: &[u32]) -> Result<u32, String> {
        let mut properties: VkPhysicalDeviceMemoryProperties = unsafe { mem::zeroed() };
        unsafe { (self.instance.vkGetPhysicalDeviceMemoryProperties)(self.physical, &mut properties) };
        wanted
            .iter()
            .find_map(|&flags| (0..properties.memoryTypeCount).find(|&index| bits & (1 << index) != 0 && properties.memoryTypes[index as usize].propertyFlags & flags == flags))
            .ok_or_else(|| "no memory of the kind the decoder needs".to_string())
    }

    unsafe fn allocate(&self, needs: &VkMemoryRequirements, wanted: &[u32]) -> Result<VkDeviceMemory, String> {
        unsafe {
            let info = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: ptr::null(),
                allocationSize: needs.size,
                memoryTypeIndex: self.memory_type(needs.memoryTypeBits, wanted)?,
            };
            let mut memory = 0;
            check("vkAllocateMemory", (self.calls.vkAllocateMemory)(self.device, &info, ptr::null(), &mut memory))?;
            Ok(memory)
        }
    }

    /// A buffer with memory of its own; `video` says the profile goes with it, and `shared` that both
    /// queues use it
    unsafe fn buffer(&self, size: u64, usage: u32, wanted: &[u32], video: bool, shared: bool) -> Result<(VkBuffer, VkDeviceMemory), String> {
        unsafe {
            let shared = shared && self.families[0] != self.families[1];
            let info = VkBufferCreateInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                pNext: if video { (&raw const self.profile.list).cast() } else { ptr::null() },
                flags: 0,
                size,
                usage,
                sharingMode: if shared { VK_SHARING_MODE_CONCURRENT } else { VK_SHARING_MODE_EXCLUSIVE },
                queueFamilyIndexCount: if shared { 2 } else { 0 },
                pQueueFamilyIndices: self.families.as_ptr(),
            };
            let mut buffer = 0;
            check("vkCreateBuffer", (self.calls.vkCreateBuffer)(self.device, &info, ptr::null(), &mut buffer))?;
            let mut needs: VkMemoryRequirements = mem::zeroed();
            (self.calls.vkGetBufferMemoryRequirements)(self.device, buffer, &mut needs);
            let memory = match self.allocate(&needs, wanted) {
                Ok(memory) => memory,
                Err(error) => {
                    (self.calls.vkDestroyBuffer)(self.device, buffer, ptr::null());
                    return Err(error);
                }
            };
            check("vkBindBufferMemory", (self.calls.vkBindBufferMemory)(self.device, buffer, memory, 0))?;
            Ok((buffer, memory))
        }
    }

    unsafe fn build(&mut self) -> Result<(), String> {
        unsafe {
            let device = self.device;
            // The stream's bytes, written by the CPU
            self.grow_bitstream(FIRST_BITSTREAM)?;
            // The picture's colours, read by the CPU
            let size = self.width as u64 * self.height as u64 * 4;
            (self.bgra_gpu, self.bgra_gpu_memory) = self.buffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &[DEVICE_LOCAL, 0], false, false)?;
            (self.bgra, self.bgra_memory) = self.buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &[HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, HOST_VISIBLE | HOST_COHERENT], false, false)?;
            let mut pointer = ptr::null_mut();
            check("vkMapMemory", (self.calls.vkMapMemory)(device, self.bgra_memory, 0, size, 0, &mut pointer))?;
            self.bgra_pointer = pointer as *const u8;

            // The colours' pipeline
            let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..2)
                .map(|binding| VkDescriptorSetLayoutBinding {
                    binding,
                    descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptorCount: 1,
                    stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
                    pImmutableSamplers: ptr::null(),
                })
                .collect();
            let set_info = VkDescriptorSetLayoutCreateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                bindingCount: 2,
                pBindings: bindings.as_ptr(),
            };
            check("vkCreateDescriptorSetLayout", (self.calls.vkCreateDescriptorSetLayout)(device, &set_info, ptr::null(), &mut self.set_layout))?;
            let range = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, offset: 0, size: TO_BGRA_PUSH_BYTES };
            let layout_info = VkPipelineLayoutCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                setLayoutCount: 1,
                pSetLayouts: &self.set_layout,
                pushConstantRangeCount: 1,
                pPushConstantRanges: &range,
            };
            check("vkCreatePipelineLayout", (self.calls.vkCreatePipelineLayout)(device, &layout_info, ptr::null(), &mut self.layout))?;
            let code = video_shader::to_bgra_shader();
            let module_info = VkShaderModuleCreateInfo { sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, pNext: ptr::null(), flags: 0, codeSize: code.len() * 4, pCode: code.as_ptr() };
            let mut module = 0;
            check("vkCreateShaderModule", (self.calls.vkCreateShaderModule)(device, &module_info, ptr::null(), &mut module))?;
            let pipeline_info = VkComputePipelineCreateInfo {
                sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module,
                    pName: c"main".as_ptr(),
                    pSpecializationInfo: ptr::null(),
                },
                layout: self.layout,
                basePipelineHandle: 0,
                basePipelineIndex: -1,
            };
            let made = (self.calls.vkCreateComputePipelines)(device, 0, 1, &pipeline_info, ptr::null(), &mut self.pipeline);
            (self.calls.vkDestroyShaderModule)(device, module, ptr::null());
            check("vkCreateComputePipelines", made)?;
            let pool_size = VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount: 2 };
            let pool_info = VkDescriptorPoolCreateInfo { sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, pNext: ptr::null(), flags: 0, maxSets: 1, poolSizeCount: 1, pPoolSizes: &pool_size };
            check("vkCreateDescriptorPool", (self.calls.vkCreateDescriptorPool)(device, &pool_info, ptr::null(), &mut self.descriptor_pool))?;
            let allocate_set = VkDescriptorSetAllocateInfo {
                sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                pNext: ptr::null(),
                descriptorPool: self.descriptor_pool,
                descriptorSetCount: 1,
                pSetLayouts: &self.set_layout,
            };
            check("vkAllocateDescriptorSets", (self.calls.vkAllocateDescriptorSets)(device, &allocate_set, &mut self.set))?;

            for (index, family) in self.families.into_iter().enumerate() {
                let pool_info = VkCommandPoolCreateInfo { sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, pNext: ptr::null(), flags: 0, queueFamilyIndex: family };
                check("vkCreateCommandPool", (self.calls.vkCreateCommandPool)(device, &pool_info, ptr::null(), &mut self.pools[index]))?;
                let allocate = VkCommandBufferAllocateInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    pNext: ptr::null(),
                    commandPool: self.pools[index],
                    level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    commandBufferCount: 1,
                };
                check("vkAllocateCommandBuffers", (self.calls.vkAllocateCommandBuffers)(device, &allocate, &mut self.commands[index]))?;
            }
            let semaphore_info = VkSemaphoreCreateInfo { sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, pNext: ptr::null(), flags: 0 };
            check("vkCreateSemaphore", (self.calls.vkCreateSemaphore)(device, &semaphore_info, ptr::null(), &mut self.decoded))?;
            let fence_info = VkFenceCreateInfo { sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, pNext: ptr::null(), flags: 0 };
            check("vkCreateFence", (self.calls.vkCreateFence)(device, &fence_info, ptr::null(), &mut self.fence))?;
            let query_info = VkQueryPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                queryType: VK_QUERY_TYPE_TIMESTAMP,
                queryCount: 6,
                pipelineStatistics: 0,
            };
            check("vkCreateQueryPool", (self.calls.vkCreateQueryPool)(device, &query_info, ptr::null(), &mut self.stamps))?;
            let mut properties: VkPhysicalDeviceProperties = mem::zeroed();
            (self.instance.vkGetPhysicalDeviceProperties)(self.physical, &mut properties);
            self.nanoseconds_per_tick = properties.limits.timestampPeriod as f64;
            Ok(())
        }
    }

    /// Room for at least `size` bytes of stream
    unsafe fn grow_bitstream(&mut self, size: u64) -> Result<(), String> {
        unsafe {
            let alignment = self.caps.video.minBitstreamBufferSizeAlignment.max(1);
            let size = size.max(FIRST_BITSTREAM).next_power_of_two().next_multiple_of(alignment);
            if size <= self.bitstream_size {
                return Ok(());
            }
            if self.bitstream != 0 {
                (self.calls.vkDestroyBuffer)(self.device, self.bitstream, ptr::null());
                (self.calls.vkFreeMemory)(self.device, self.bitstream_memory, ptr::null());
                (self.bitstream, self.bitstream_memory, self.bitstream_size) = (0, 0, 0);
            }
            (self.bitstream, self.bitstream_memory) = self.buffer(size, VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR, &[HOST_VISIBLE | HOST_COHERENT], true, false)?;
            let mut pointer = ptr::null_mut();
            check("vkMapMemory", (self.calls.vkMapMemory)(self.device, self.bitstream_memory, 0, size, 0, &mut pointer))?;
            self.bitstream_pointer = pointer as *mut u8;
            self.bitstream_size = size;
            Ok(())
        }
    }

    /// The session, its parameters, its pictures and the NV12 buffer, for the stream's current size
    unsafe fn open_session(&mut self, sps: &StdVideoH264SequenceParameterSet, pps: &[StdVideoH264PictureParameterSet], coded: (u32, u32)) -> Result<(), String> {
        unsafe {
            if let Some(old) = self.session.take() {
                self.close_session(old);
            }
            let device = self.device;
            let (least, most) = (self.caps.video.minCodedExtent, self.caps.video.maxCodedExtent);
            if coded.0 < least.width || coded.1 < least.height || coded.0 > most.width || coded.1 > most.height {
                return Err(format!("the GPU decodes {}x{} to {}x{}, and the stream is {}x{}", least.width, least.height, most.width, most.height, coded.0, coded.1));
            }
            // The picture image's format, for what's done with it
            let usage = VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR | VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR;
            let format_info = VkPhysicalDeviceVideoFormatInfoKHR { sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR, pNext: (&raw const self.profile.list).cast(), imageUsage: usage };
            let mut count = 0;
            check("the decoder's formats", (self.instance.vkGetPhysicalDeviceVideoFormatPropertiesKHR)(self.physical, &format_info, &mut count, ptr::null_mut()))?;
            let mut formats: Vec<VkVideoFormatPropertiesKHR> = vec![mem::zeroed(); count as usize];
            for format in &mut formats {
                format.sType = VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR;
            }
            check("the decoder's formats", (self.instance.vkGetPhysicalDeviceVideoFormatPropertiesKHR)(self.physical, &format_info, &mut count, formats.as_mut_ptr()))?;
            let format = formats
                .iter()
                .take(count as usize)
                .find(|format| format.format == NV12 && format.imageTiling == VK_IMAGE_TILING_OPTIMAL)
                .ok_or("the decoder keeps no NV12 pictures")?;
            if format.imageUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT == 0 {
                return Err("the decoder's pictures can't be copied out".to_string());
            }
            let image_flags = format.imageCreateFlags;

            let mut session = Session { coded, ..Session::default() };
            let session_info = VkVideoSessionCreateInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
                pNext: ptr::null(),
                queueFamilyIndex: self.families[0],
                flags: 0,
                pVideoProfile: &self.profile.profile,
                pictureFormat: NV12,
                maxCodedExtent: VkExtent2D { width: coded.0, height: coded.1 },
                referencePictureFormat: NV12,
                maxDpbSlots: 2,
                maxActiveReferencePictures: 1,
                pStdHeaderVersion: &self.caps.video.stdHeaderVersion,
            };
            let result = (self.calls.vkCreateVideoSessionKHR)(device, &session_info, ptr::null(), &mut session.session);
            self.session = Some(session);
            check("vkCreateVideoSessionKHR", result)?;
            let session = self.session.as_mut().unwrap();
            let mut count = 0;
            check("vkGetVideoSessionMemoryRequirementsKHR", (self.calls.vkGetVideoSessionMemoryRequirementsKHR)(device, session.session, &mut count, ptr::null_mut()))?;
            let mut needs: Vec<VkVideoSessionMemoryRequirementsKHR> = vec![mem::zeroed(); count as usize];
            for need in &mut needs {
                need.sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR;
            }
            check("vkGetVideoSessionMemoryRequirementsKHR", (self.calls.vkGetVideoSessionMemoryRequirementsKHR)(device, session.session, &mut count, needs.as_mut_ptr()))?;
            let session_handle = session.session;
            let mut binds = Vec::new();
            let mut memories = Vec::new();
            for need in needs.iter().take(count as usize) {
                let memory = self.allocate(&need.memoryRequirements, &[0])?;
                memories.push(memory);
                binds.push(VkBindVideoSessionMemoryInfoKHR {
                    sType: VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
                    pNext: ptr::null(),
                    memoryBindIndex: need.memoryBindIndex,
                    memory,
                    memoryOffset: 0,
                    memorySize: need.memoryRequirements.size,
                });
            }
            self.session.as_mut().unwrap().memory = memories;
            if !binds.is_empty() {
                check("vkBindVideoSessionMemoryKHR", (self.calls.vkBindVideoSessionMemoryKHR)(device, session_handle, binds.len() as u32, binds.as_ptr()))?;
            }
            self.set_parameters(sps, pps)?;

            // Two pictures: the one being decoded and the one before it
            let image_info = VkImageCreateInfo {
                sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                pNext: (&raw const self.profile.list).cast(),
                flags: image_flags,
                imageType: VK_IMAGE_TYPE_2D,
                format: NV12,
                extent: VkExtent3D { width: coded.0, height: coded.1, depth: 1 },
                mipLevels: 1,
                arrayLayers: 2,
                samples: VK_SAMPLE_COUNT_1_BIT,
                tiling: VK_IMAGE_TILING_OPTIMAL,
                usage: usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: ptr::null(),
                initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            };
            let mut image = 0;
            check("vkCreateImage", (self.calls.vkCreateImage)(device, &image_info, ptr::null(), &mut image))?;
            self.session.as_mut().unwrap().pictures = image;
            let mut needs: VkMemoryRequirements = mem::zeroed();
            (self.calls.vkGetImageMemoryRequirements)(device, image, &mut needs);
            let memory = self.allocate(&needs, &[0])?;
            self.session.as_mut().unwrap().pictures_memory = memory;
            check("vkBindImageMemory", (self.calls.vkBindImageMemory)(device, image, memory, 0))?;
            for layer in 0..2 {
                let view_info = VkImageViewCreateInfo {
                    sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                    image,
                    viewType: VK_IMAGE_VIEW_TYPE_2D,
                    format: NV12,
                    components: mem::zeroed(),
                    subresourceRange: VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: layer, layerCount: 1 },
                };
                let mut view = 0;
                check("vkCreateImageView", (self.calls.vkCreateImageView)(device, &view_info, ptr::null(), &mut view))?;
                self.session.as_mut().unwrap().views[layer as usize] = view;
            }

            // The picture's NV12, written on the decoding queue and read on the compute one
            let nv12_size = video_shader::nv12_size(coded.0, coded.1);
            let (nv12, nv12_memory) = self.buffer(nv12_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &[0], false, true)?;
            let session = self.session.as_mut().unwrap();
            (session.nv12, session.nv12_memory) = (nv12, nv12_memory);
            let infos = [
                VkDescriptorBufferInfo { buffer: nv12, offset: 0, range: nv12_size },
                VkDescriptorBufferInfo { buffer: self.bgra_gpu, offset: 0, range: self.width as u64 * self.height as u64 * 4 },
            ];
            let writes: Vec<VkWriteDescriptorSet> = (0..2)
                .map(|binding| VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: ptr::null(),
                    dstSet: self.set,
                    dstBinding: binding as u32,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pImageInfo: ptr::null(),
                    pBufferInfo: &infos[binding],
                    pTexelBufferView: ptr::null(),
                })
                .collect();
            (self.calls.vkUpdateDescriptorSets)(device, 2, writes.as_ptr(), 0, ptr::null());
            self.last = None;
            Ok(())
        }
    }

    /// The session's parameter sets, made again whenever the stream sends new ones
    unsafe fn set_parameters(&mut self, sps: &StdVideoH264SequenceParameterSet, pps: &[StdVideoH264PictureParameterSet]) -> Result<(), String> {
        unsafe {
            let session = self.session.as_mut().ok_or("no session")?;
            if session.parameters != 0 {
                (self.calls.vkDestroyVideoSessionParametersKHR)(self.device, session.parameters, ptr::null());
                session.parameters = 0;
            }
            let add = VkVideoDecodeH264SessionParametersAddInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
                pNext: ptr::null(),
                stdSPSCount: 1,
                pStdSPSs: sps,
                stdPPSCount: pps.len() as u32,
                pStdPPSs: pps.as_ptr(),
            };
            let h264 = VkVideoDecodeH264SessionParametersCreateInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
                pNext: ptr::null(),
                maxStdSPSCount: 1,
                maxStdPPSCount: pps.len().max(1) as u32,
                pParametersAddInfo: &add,
            };
            let info = VkVideoSessionParametersCreateInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
                pNext: (&raw const h264).cast(),
                flags: 0,
                videoSessionParametersTemplate: 0,
                videoSession: session.session,
            };
            check("vkCreateVideoSessionParametersKHR", (self.calls.vkCreateVideoSessionParametersKHR)(self.device, &info, ptr::null(), &mut session.parameters))
        }
    }

    unsafe fn close_session(&mut self, session: Session) {
        unsafe {
            let (calls, device) = (&self.calls, self.device);
            for view in session.views {
                if view != 0 {
                    (calls.vkDestroyImageView)(device, view, ptr::null());
                }
            }
            if session.pictures != 0 {
                (calls.vkDestroyImage)(device, session.pictures, ptr::null());
            }
            if session.nv12 != 0 {
                (calls.vkDestroyBuffer)(device, session.nv12, ptr::null());
            }
            if session.parameters != 0 {
                (calls.vkDestroyVideoSessionParametersKHR)(device, session.parameters, ptr::null());
            }
            if session.session != 0 {
                (calls.vkDestroyVideoSessionKHR)(device, session.session, ptr::null());
            }
            for memory in session.memory.into_iter().chain([session.pictures_memory, session.nv12_memory]) {
                if memory != 0 {
                    (calls.vkFreeMemory)(device, memory, ptr::null());
                }
            }
        }
    }

    /// Decodes one frame's bytes, as the lender sent them, into `out`: 4 bytes a pixel, blue first, `width`
    /// by `height`. Returns whether a picture came out: a frame coded against one this decoder never saw
    /// gives none, and the caller asks for a key frame.
    pub fn decode(&mut self, frame: &[u8], out: &mut [u8]) -> Result<bool, String> {
        unsafe { self.decode_to(frame, || Ok(Target::Host(out))) }
    }

    /// Decodes one frame's bytes into the target `target` gives, which it asks for only once it knows a picture
    /// will come out: a swapchain's image is taken only to be presented. Returns whether a picture came out, as
    /// `decode` does.
    ///
    /// # Safety
    /// An image target is this device's, made for transfers into it, and its semaphores are this device's.
    pub unsafe fn decode_to<'t>(&mut self, frame: &[u8], target: impl FnOnce() -> Result<Target<'t>, String>) -> Result<bool, String> {
        unsafe {
            if self.pending {
                return Err("the decoder is still on a frame that took too long".to_string());
            }
            let picture = self.reader.frame(frame)?;
            if picture.idr && (self.reader.parameters_changed || self.session.is_none()) {
                let sps = self.reader.sps.iter().find(|sps| sps.sps.seq_parameter_set_id == picture.sps_id).ok_or("no sequence parameter set")?.clone();
                let pps = self.reader.pps.clone();
                let coded = sps.coded_size();
                let same_size = self.session.as_ref().is_some_and(|session| session.coded == coded);
                if same_size {
                    self.set_parameters(&sps.std(), &pps)?;
                } else {
                    self.open_session(&sps.std(), &pps, coded)?;
                }
            }
            if self.session.is_none() || (!picture.idr && self.last.is_none()) {
                return Ok(false);
            }
            let target = target()?;
            if let Target::Host(out) = &target {
                assert!(out.len() >= self.width as usize * self.height as usize * 4);
            }
            let host = matches!(target, Target::Host(_));
            if !host && self.picture.is_none() {
                self.picture = Some(self.picture_image()?);
            }
            self.decode_picture(frame, &picture, &target)?;
            if let Target::Host(out) = target {
                let length = self.width as usize * self.height as usize * 4;
                ptr::copy_nonoverlapping(self.bgra_pointer, out.as_mut_ptr(), length);
            }
            Ok(true)
        }
    }

    /// An image of the picture's size in the window's colours, to stretch onto a swapchain's
    unsafe fn picture_image(&self) -> Result<(VkImage, VkDeviceMemory), String> {
        unsafe {
            let info = VkImageCreateInfo {
                sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                imageType: VK_IMAGE_TYPE_2D,
                format: VK_FORMAT_B8G8R8A8_UNORM,
                extent: VkExtent3D { width: self.width, height: self.height, depth: 1 },
                mipLevels: 1,
                arrayLayers: 1,
                samples: VK_SAMPLE_COUNT_1_BIT,
                tiling: VK_IMAGE_TILING_OPTIMAL,
                usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: ptr::null(),
                initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            };
            let mut image = 0;
            check("vkCreateImage", (self.calls.vkCreateImage)(self.device, &info, ptr::null(), &mut image))?;
            let mut needs: VkMemoryRequirements = mem::zeroed();
            (self.calls.vkGetImageMemoryRequirements)(self.device, image, &mut needs);
            let memory = match self.allocate(&needs, &[DEVICE_LOCAL, 0]) {
                Ok(memory) => memory,
                Err(error) => {
                    (self.calls.vkDestroyImage)(self.device, image, ptr::null());
                    return Err(error);
                }
            };
            check("vkBindImageMemory", (self.calls.vkBindImageMemory)(self.device, image, memory, 0))?;
            Ok((image, memory))
        }
    }

    unsafe fn decode_picture(&mut self, frame: &[u8], picture: &Picture, target: &Target) -> Result<(), String> {
        unsafe {
            let alignment = self.caps.video.minBitstreamBufferSizeAlignment.max(1);
            let range = (frame.len() as u64).next_multiple_of(alignment);
            self.grow_bitstream(range)?;
            ptr::copy_nonoverlapping(frame.as_ptr(), self.bitstream_pointer, frame.len());
            ptr::write_bytes(self.bitstream_pointer.add(frame.len()), 0, (range - frame.len() as u64) as usize);

            let calls = &self.calls;
            let device = self.device;
            let session = self.session.as_ref().unwrap();
            let (coded_width, coded_height) = session.coded;
            let first = !session.reset;
            if picture.idr {
                self.last = None;
            }
            let setup = self.last.map_or(0, |(slot, _)| 1 - slot);

            // Decoding, and copying the picture out, on the decoding queue
            let commands = self.commands[0];
            check("vkResetCommandPool", (calls.vkResetCommandPool)(device, self.pools[0], 0))?;
            let begin = VkCommandBufferBeginInfo { sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, pNext: ptr::null(), flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, pInheritanceInfo: ptr::null() };
            check("vkBeginCommandBuffer", (calls.vkBeginCommandBuffer)(commands, &begin))?;
            let layout = |from: VkImageLayout, to: VkImageLayout, layer: u32, layers: u32| VkImageMemoryBarrier {
                sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                pNext: ptr::null(),
                srcAccessMask: VK_ACCESS_MEMORY_WRITE_BIT,
                dstAccessMask: VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                oldLayout: from,
                newLayout: to,
                srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                image: session.pictures,
                subresourceRange: VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: layer, layerCount: layers },
            };
            let barrier = |barrier: VkImageMemoryBarrier| {
                (calls.vkCmdPipelineBarrier)(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, ptr::null(), 0, ptr::null(), 1, &barrier);
            };
            if first {
                barrier(layout(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR, 0, 2));
            }
            (calls.vkCmdResetQueryPool)(commands, self.stamps, 0, 6);
            (calls.vkCmdWriteTimestamp)(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.stamps, 0);

            let resource = |layer: usize| VkVideoPictureResourceInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                pNext: ptr::null(),
                codedOffset: VkOffset2D { x: 0, y: 0 },
                codedExtent: VkExtent2D { width: coded_width, height: coded_height },
                baseArrayLayer: 0,
                imageViewBinding: session.views[layer],
            };
            let resources = [resource(0), resource(1)];
            let this = StdVideoDecodeH264ReferenceInfo { flags: 0, FrameNum: picture.frame_num as u16, reserved: 0, PicOrderCnt: [picture.poc, picture.poc] };
            let setup_info = VkVideoDecodeH264DpbSlotInfoKHR { sType: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR, pNext: ptr::null(), pStdReferenceInfo: &this };
            let reference = self.last;
            let reference_std = reference.map_or(StdVideoDecodeH264ReferenceInfo::default(), |(_, info)| info);
            let reference_info = VkVideoDecodeH264DpbSlotInfoKHR { sType: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR, pNext: ptr::null(), pStdReferenceInfo: &reference_std };
            let slot = |index: i32, layer: usize, info: &VkVideoDecodeH264DpbSlotInfoKHR| VkVideoReferenceSlotInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                pNext: (info as *const VkVideoDecodeH264DpbSlotInfoKHR).cast(),
                slotIndex: index,
                pPictureResource: &resources[layer],
            };
            let reference_slot = reference.map(|(layer, _)| slot(layer as i32, layer, &reference_info));
            let setup_slot = slot(setup as i32, setup, &setup_info);
            let mut bound = Vec::new();
            bound.extend(reference_slot.as_ref().map(|reference| slot(reference.slotIndex, reference.slotIndex as usize, &reference_info)));
            bound.push(slot(-1, setup, &setup_info));
            let begin_coding = VkVideoBeginCodingInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
                pNext: ptr::null(),
                flags: 0,
                videoSession: session.session,
                videoSessionParameters: session.parameters,
                referenceSlotCount: bound.len() as u32,
                pReferenceSlots: bound.as_ptr(),
            };
            (calls.vkCmdBeginVideoCodingKHR)(commands, &begin_coding);
            if first {
                let control = VkVideoCodingControlInfoKHR { sType: VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR, pNext: ptr::null(), flags: VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR };
                (calls.vkCmdControlVideoCodingKHR)(commands, &control);
            }
            let mut flags = 0;
            if picture.idr {
                flags |= DECODE_PICTURE_IDR;
            }
            if picture.intra {
                flags |= DECODE_PICTURE_IS_INTRA;
            }
            if picture.reference {
                flags |= DECODE_PICTURE_IS_REFERENCE;
            }
            let std_picture = StdVideoDecodeH264PictureInfo {
                flags,
                seq_parameter_set_id: picture.sps_id,
                pic_parameter_set_id: picture.pps_id,
                reserved1: 0,
                reserved2: 0,
                frame_num: picture.frame_num as u16,
                idr_pic_id: picture.idr_pic_id as u16,
                PicOrderCnt: [picture.poc, picture.poc],
            };
            let h264_picture = VkVideoDecodeH264PictureInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR,
                pNext: ptr::null(),
                pStdPictureInfo: &std_picture,
                sliceCount: picture.slice_offsets.len() as u32,
                pSliceOffsets: picture.slice_offsets.as_ptr(),
            };
            let decode = VkVideoDecodeInfoKHR {
                sType: VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
                pNext: (&raw const h264_picture).cast(),
                flags: 0,
                srcBuffer: self.bitstream,
                srcBufferOffset: 0,
                srcBufferRange: range,
                dstPictureResource: resources[setup],
                pSetupReferenceSlot: &setup_slot,
                referenceSlotCount: reference_slot.is_some() as u32,
                pReferenceSlots: reference_slot.as_ref().map_or(ptr::null(), |slot| slot as *const _),
            };
            (calls.vkCmdDecodeVideoKHR)(commands, &decode);
            let end_coding = VkVideoEndCodingInfoKHR { sType: VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR, pNext: ptr::null(), flags: 0 };
            (calls.vkCmdEndVideoCodingKHR)(commands, &end_coding);
            (calls.vkCmdWriteTimestamp)(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self.stamps, 1);

            // The picture out to the NV12 buffer, and back to being kept
            barrier(layout(VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, setup as u32, 1));
            let plane = |aspect: u32, offset: u64, width: u32, height: u32| VkBufferImageCopy {
                bufferOffset: offset,
                bufferRowLength: 0,
                bufferImageHeight: 0,
                imageSubresource: VkImageSubresourceLayers { aspectMask: aspect, mipLevel: 0, baseArrayLayer: setup as u32, layerCount: 1 },
                imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                imageExtent: VkExtent3D { width, height, depth: 1 },
            };
            let planes = [
                plane(VK_IMAGE_ASPECT_PLANE_0_BIT, 0, coded_width, coded_height),
                plane(VK_IMAGE_ASPECT_PLANE_1_BIT, coded_width as u64 * coded_height as u64, coded_width / 2, coded_height / 2),
            ];
            (calls.vkCmdCopyImageToBuffer)(commands, session.pictures, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, session.nv12, 2, planes.as_ptr());
            barrier(layout(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR, setup as u32, 1));
            (calls.vkCmdWriteTimestamp)(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self.stamps, 2);
            check("vkEndCommandBuffer", (calls.vkEndCommandBuffer)(commands))?;
            let submit = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: ptr::null(),
                pWaitDstStageMask: ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &commands,
                signalSemaphoreCount: !self.cpu_wait as u32,
                pSignalSemaphores: &self.decoded,
            };
            let started = Instant::now();
            check("vkQueueSubmit", (calls.vkQueueSubmit)(self.decode_queue, 1, &submit, if self.cpu_wait { self.fence } else { 0 }))?;
            if self.cpu_wait {
                self.pending = true;
                check("vkWaitForFences", (calls.vkWaitForFences)(device, 1, &self.fence, 1, FRAME_WAIT))?;
                self.pending = false;
                check("vkResetFences", (calls.vkResetFences)(device, 1, &self.fence))?;
                self.decoding += started.elapsed();
            }
            let coloured = Instant::now();

            // The colours, on the compute queue once the picture is out
            let commands = self.commands[1];
            check("vkResetCommandPool", (calls.vkResetCommandPool)(device, self.pools[1], 0))?;
            check("vkBeginCommandBuffer", (calls.vkBeginCommandBuffer)(commands, &begin))?;
            (calls.vkCmdWriteTimestamp)(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.stamps, 3);
            (calls.vkCmdBindPipeline)(commands, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline);
            (calls.vkCmdBindDescriptorSets)(commands, VK_PIPELINE_BIND_POINT_COMPUTE, self.layout, 0, 1, &self.set, 0, ptr::null());
            let constants = video_shader::to_bgra_push_constants(self.width, self.height, coded_width, coded_height);
            (calls.vkCmdPushConstants)(commands, self.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, TO_BGRA_PUSH_BYTES, constants.as_ptr().cast());
            let (across, down) = video_shader::groups(coded_width, coded_height);
            (calls.vkCmdDispatch)(commands, across, down, 1);
            (calls.vkCmdWriteTimestamp)(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self.stamps, 4);
            let written = VkMemoryBarrier { sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER, pNext: ptr::null(), srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT, dstAccessMask: VK_ACCESS_TRANSFER_READ_BIT };
            (calls.vkCmdPipelineBarrier)(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &written, 0, ptr::null(), 0, ptr::null());
            let (mut waits, mut stages, mut signals) = (Vec::new(), Vec::new(), Vec::new());
            if !self.cpu_wait {
                waits.push(self.decoded);
                stages.push(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            }
            match *target {
                Target::Host(_) => {
                    let whole = VkBufferCopy { srcOffset: 0, dstOffset: 0, size: self.width as u64 * self.height as u64 * 4 };
                    (calls.vkCmdCopyBuffer)(commands, self.bgra_gpu, self.bgra, 1, &whole);
                    let readable = VkMemoryBarrier { sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER, pNext: ptr::null(), srcAccessMask: VK_ACCESS_TRANSFER_WRITE_BIT, dstAccessMask: VK_ACCESS_HOST_READ_BIT };
                    (calls.vkCmdPipelineBarrier)(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &readable, 0, ptr::null(), 0, ptr::null());
                }
                Target::Image { image, extent, wait, signal } => {
                    let (picture, _) = self.picture.ok_or("no picture image")?;
                    let whole = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
                    let layout = |image: VkImage, from: VkImageLayout, to: VkImageLayout, source: u32, target: u32| VkImageMemoryBarrier {
                        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        pNext: ptr::null(),
                        srcAccessMask: source,
                        dstAccessMask: target,
                        oldLayout: from,
                        newLayout: to,
                        srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                        dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                        image,
                        subresourceRange: whole,
                    };
                    let barrier = |barrier: VkImageMemoryBarrier| {
                        (calls.vkCmdPipelineBarrier)(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, ptr::null(), 0, ptr::null(), 1, &barrier);
                    };
                    barrier(layout(picture, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT));
                    let layers = VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 };
                    let region = VkBufferImageCopy {
                        bufferOffset: 0,
                        bufferRowLength: 0,
                        bufferImageHeight: 0,
                        imageSubresource: layers,
                        imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                        imageExtent: VkExtent3D { width: self.width, height: self.height, depth: 1 },
                    };
                    (calls.vkCmdCopyBufferToImage)(commands, self.bgra_gpu, picture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                    barrier(layout(picture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT));
                    barrier(layout(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT));
                    let blit = VkImageBlit {
                        srcSubresource: layers,
                        srcOffsets: [VkOffset3D { x: 0, y: 0, z: 0 }, VkOffset3D { x: self.width as i32, y: self.height as i32, z: 1 }],
                        dstSubresource: layers,
                        dstOffsets: [VkOffset3D { x: 0, y: 0, z: 0 }, VkOffset3D { x: extent.0 as i32, y: extent.1 as i32, z: 1 }],
                    };
                    (calls.vkCmdBlitImage)(commands, picture, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
                    let presentable = layout(image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_TRANSFER_WRITE_BIT, 0);
                    (calls.vkCmdPipelineBarrier)(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, ptr::null(), 0, ptr::null(), 1, &presentable);
                    waits.push(wait);
                    stages.push(VK_PIPELINE_STAGE_TRANSFER_BIT);
                    signals.push(signal);
                }
            }
            (calls.vkCmdWriteTimestamp)(commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self.stamps, 5);
            check("vkEndCommandBuffer", (calls.vkEndCommandBuffer)(commands))?;
            let submit = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: waits.len() as u32,
                pWaitSemaphores: waits.as_ptr(),
                pWaitDstStageMask: stages.as_ptr(),
                commandBufferCount: 1,
                pCommandBuffers: &commands,
                signalSemaphoreCount: signals.len() as u32,
                pSignalSemaphores: signals.as_ptr(),
            };
            check("vkQueueSubmit", (calls.vkQueueSubmit)(self.compute_queue, 1, &submit, self.fence))?;
            self.pending = true;
            let waited = (calls.vkWaitForFences)(device, 1, &self.fence, 1, FRAME_WAIT);
            if waited == VK_TIMEOUT {
                return Err("the GPU took too long over a picture".to_string());
            }
            check("vkWaitForFences", waited)?;
            self.pending = false;
            check("vkResetFences", (calls.vkResetFences)(device, 1, &self.fence))?;
            if self.cpu_wait {
                self.colours += coloured.elapsed();
            } else {
                self.decoding += started.elapsed();
            }
            // The decoding queue's stamps are 32 bits; each pair is read as the difference, which wraps right
            let mut ticks = [0u64; 6];
            if (calls.vkGetQueryPoolResults)(device, self.stamps, 0, 6, 48, ticks.as_mut_ptr().cast(), 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS {
                let span = |from: usize, to: usize, bits32: bool| {
                    let ticks = if bits32 { (ticks[to] as u32).wrapping_sub(ticks[from] as u32) as u64 } else { ticks[to].saturating_sub(ticks[from]) };
                    Duration::from_nanos((ticks as f64 * self.nanoseconds_per_tick) as u64)
                };
                for (step, (from, to, bits32)) in [(0, 1, true), (1, 2, true), (3, 4, false), (4, 5, false)].into_iter().enumerate() {
                    self.steps[step] += span(from, to, bits32);
                }
            }
            if let Some(session) = self.session.as_mut() {
                session.reset = true;
            }
            self.last = picture.reference.then_some((setup, this));
            Ok(())
        }
    }

    /// Gives back everything it made
    ///
    /// # Safety
    /// The device is still there.
    pub unsafe fn destroy(&mut self) {
        unsafe {
            if mem::take(&mut self.pending) {
                (self.calls.vkWaitForFences)(self.device, 1, &self.fence, 1, FRAME_WAIT * 5);
            }
            if let Some(session) = self.session.take() {
                self.close_session(session);
            }
            let (calls, device) = (&self.calls, self.device);
            if let Some((image, memory)) = self.picture.take() {
                (calls.vkDestroyImage)(device, image, ptr::null());
                (calls.vkFreeMemory)(device, memory, ptr::null());
            }
            if self.fence != 0 {
                (calls.vkDestroyFence)(device, self.fence, ptr::null());
            }
            if self.stamps != 0 {
                (calls.vkDestroyQueryPool)(device, self.stamps, ptr::null());
            }
            if self.decoded != 0 {
                (calls.vkDestroySemaphore)(device, self.decoded, ptr::null());
            }
            for pool in self.pools {
                if pool != 0 {
                    (calls.vkDestroyCommandPool)(device, pool, ptr::null());
                }
            }
            if self.descriptor_pool != 0 {
                (calls.vkDestroyDescriptorPool)(device, self.descriptor_pool, ptr::null());
            }
            if self.pipeline != 0 {
                (calls.vkDestroyPipeline)(device, self.pipeline, ptr::null());
            }
            if self.layout != 0 {
                (calls.vkDestroyPipelineLayout)(device, self.layout, ptr::null());
            }
            if self.set_layout != 0 {
                (calls.vkDestroyDescriptorSetLayout)(device, self.set_layout, ptr::null());
            }
            for (buffer, memory) in [(self.bitstream, self.bitstream_memory), (self.bgra, self.bgra_memory), (self.bgra_gpu, self.bgra_gpu_memory)] {
                if buffer != 0 {
                    (calls.vkDestroyBuffer)(device, buffer, ptr::null());
                }
                if memory != 0 {
                    (calls.vkFreeMemory)(device, memory, ptr::null());
                }
            }
            (self.fence, self.decoded, self.pools, self.descriptor_pool, self.pipeline, self.layout, self.set_layout) = (0, 0, [0; 2], 0, 0, 0, 0);
            (self.bitstream, self.bitstream_memory, self.bgra, self.bgra_memory, self.bgra_gpu, self.bgra_gpu_memory) = (0, 0, 0, 0, 0, 0);
        }
    }
}
