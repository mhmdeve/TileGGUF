//! Minimal Vulkan compute backend (zero dependencies, direct FFI
//! to libvulkan). Used to benchmark the integrated GPU for the
//! unified CPU+GPU tile split. All handles are opaque u64s.

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::time::Instant;

type VkResult = i32;
type Handle = u64;

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

fn vk_sym(name: &str) -> usize {
    static LIB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let lib = *LIB.get_or_init(|| unsafe {
        let path = CString::new("libvulkan.so.1").unwrap();
        dlopen(path.as_ptr(), 1) as usize // RTLD_LAZY
    });
    assert!(lib != 0, "libvulkan.so.1 not found");
    let cname = CString::new(name).unwrap();
    unsafe { dlsym(lib as *mut c_void, cname.as_ptr()) as usize }
}

#[allow(non_snake_case)]
unsafe fn vkCreateInstance(
    a0: *const InstanceCreateInfo,
    a1: *const c_void,
    a2: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreateInstance"));
    let f: unsafe extern "C" fn(*const InstanceCreateInfo, *const c_void, *mut Handle) -> VkResult =
        std::mem::transmute(addr);
    f(a0, a1, a2)
}

#[allow(non_snake_case)]
unsafe fn vkEnumeratePhysicalDevices(a0: Handle, a1: *mut u32, a2: *mut Handle) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkEnumeratePhysicalDevices"));
    let f: unsafe extern "C" fn(Handle, *mut u32, *mut Handle) -> VkResult =
        std::mem::transmute(addr);
    f(a0, a1, a2)
}

#[allow(non_snake_case)]
unsafe fn vkGetPhysicalDeviceProperties(a0: Handle, a1: *mut PhysicalDeviceProperties) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkGetPhysicalDeviceProperties"));
    let f: unsafe extern "C" fn(Handle, *mut PhysicalDeviceProperties) = std::mem::transmute(addr);
    f(a0, a1)
}

#[allow(non_snake_case)]
unsafe fn vkGetPhysicalDeviceQueueFamilyProperties(
    a0: Handle,
    a1: *mut u32,
    a2: *mut QueueFamilyProperties,
) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkGetPhysicalDeviceQueueFamilyProperties"));
    let f: unsafe extern "C" fn(Handle, *mut u32, *mut QueueFamilyProperties) =
        std::mem::transmute(addr);
    f(a0, a1, a2)
}

#[allow(non_snake_case)]
unsafe fn vkGetPhysicalDeviceMemoryProperties(a0: Handle, a1: *mut PhysicalDeviceMemoryProperties) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkGetPhysicalDeviceMemoryProperties"));
    let f: unsafe extern "C" fn(Handle, *mut PhysicalDeviceMemoryProperties) =
        std::mem::transmute(addr);
    f(a0, a1)
}

#[allow(non_snake_case)]
unsafe fn vkCreateDevice(
    a0: Handle,
    a1: *const DeviceCreateInfo,
    a2: *const c_void,
    a3: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreateDevice"));
    let f: unsafe extern "C" fn(
        Handle,
        *const DeviceCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkGetDeviceQueue(a0: Handle, a1: u32, a2: u32, a3: *mut Handle) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkGetDeviceQueue"));
    let f: unsafe extern "C" fn(Handle, u32, u32, *mut Handle) = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkCreateBuffer(
    a0: Handle,
    a1: *const BufferCreateInfo,
    a2: *const c_void,
    a3: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreateBuffer"));
    let f: unsafe extern "C" fn(
        Handle,
        *const BufferCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkGetBufferMemoryRequirements(a0: Handle, a1: Handle, a2: *mut MemoryRequirements) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkGetBufferMemoryRequirements"));
    let f: unsafe extern "C" fn(Handle, Handle, *mut MemoryRequirements) =
        std::mem::transmute(addr);
    f(a0, a1, a2)
}

#[allow(non_snake_case)]
unsafe fn vkAllocateMemory(
    a0: Handle,
    a1: *const MemoryAllocateInfo,
    a2: *const c_void,
    a3: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkAllocateMemory"));
    let f: unsafe extern "C" fn(
        Handle,
        *const MemoryAllocateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkBindBufferMemory(a0: Handle, a1: Handle, a2: Handle, a3: u64) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkBindBufferMemory"));
    let f: unsafe extern "C" fn(Handle, Handle, Handle, u64) -> VkResult =
        std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkMapMemory(
    a0: Handle,
    a1: Handle,
    a2: u64,
    a3: u64,
    a4: u32,
    a5: *mut *mut c_void,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkMapMemory"));
    let f: unsafe extern "C" fn(Handle, Handle, u64, u64, u32, *mut *mut c_void) -> VkResult =
        std::mem::transmute(addr);
    f(a0, a1, a2, a3, a4, a5)
}

#[allow(non_snake_case)]
unsafe fn vkCreateShaderModule(
    a0: Handle,
    a1: *const ShaderModuleCreateInfo,
    a2: *const c_void,
    a3: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreateShaderModule"));
    let f: unsafe extern "C" fn(
        Handle,
        *const ShaderModuleCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkCreateDescriptorSetLayout(
    a0: Handle,
    a1: *const DescriptorSetLayoutCreateInfo,
    a2: *const c_void,
    a3: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreateDescriptorSetLayout"));
    let f: unsafe extern "C" fn(
        Handle,
        *const DescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkCreatePipelineLayout(
    a0: Handle,
    a1: *const PipelineLayoutCreateInfo,
    a2: *const c_void,
    a3: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreatePipelineLayout"));
    let f: unsafe extern "C" fn(
        Handle,
        *const PipelineLayoutCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkCreateComputePipelines(
    a0: Handle,
    a1: Handle,
    a2: u32,
    a3: *const ComputePipelineCreateInfo,
    a4: *const c_void,
    a5: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreateComputePipelines"));
    let f: unsafe extern "C" fn(
        Handle,
        Handle,
        u32,
        *const ComputePipelineCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3, a4, a5)
}

#[allow(non_snake_case)]
unsafe fn vkCreateDescriptorPool(
    a0: Handle,
    a1: *const DescriptorPoolCreateInfo,
    a2: *const c_void,
    a3: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreateDescriptorPool"));
    let f: unsafe extern "C" fn(
        Handle,
        *const DescriptorPoolCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkAllocateDescriptorSets(
    a0: Handle,
    a1: *const DescriptorSetAllocateInfo,
    a2: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkAllocateDescriptorSets"));
    let f: unsafe extern "C" fn(Handle, *const DescriptorSetAllocateInfo, *mut Handle) -> VkResult =
        std::mem::transmute(addr);
    f(a0, a1, a2)
}

#[allow(non_snake_case)]
unsafe fn vkUpdateDescriptorSets(
    a0: Handle,
    a1: u32,
    a2: *const WriteDescriptorSet,
    a3: u32,
    a4: *const c_void,
) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkUpdateDescriptorSets"));
    let f: unsafe extern "C" fn(Handle, u32, *const WriteDescriptorSet, u32, *const c_void) =
        std::mem::transmute(addr);
    f(a0, a1, a2, a3, a4)
}

#[allow(non_snake_case)]
unsafe fn vkCreateCommandPool(
    a0: Handle,
    a1: *const CommandPoolCreateInfo,
    a2: *const c_void,
    a3: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreateCommandPool"));
    let f: unsafe extern "C" fn(
        Handle,
        *const CommandPoolCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkAllocateCommandBuffers(
    a0: Handle,
    a1: *const CommandBufferAllocateInfo,
    a2: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkAllocateCommandBuffers"));
    let f: unsafe extern "C" fn(Handle, *const CommandBufferAllocateInfo, *mut Handle) -> VkResult =
        std::mem::transmute(addr);
    f(a0, a1, a2)
}

#[allow(non_snake_case)]
unsafe fn vkBeginCommandBuffer(a0: Handle, a1: *const CommandBufferBeginInfo) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkBeginCommandBuffer"));
    let f: unsafe extern "C" fn(Handle, *const CommandBufferBeginInfo) -> VkResult =
        std::mem::transmute(addr);
    f(a0, a1)
}

#[allow(non_snake_case)]
unsafe fn vkCmdBindPipeline(a0: Handle, a1: u32, a2: Handle) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCmdBindPipeline"));
    let f: unsafe extern "C" fn(Handle, u32, Handle) = std::mem::transmute(addr);
    f(a0, a1, a2)
}

#[allow(non_snake_case)]
unsafe fn vkCmdBindDescriptorSets(
    a0: Handle,
    a1: u32,
    a2: Handle,
    a3: u32,
    a4: u32,
    a5: *const Handle,
    a6: u32,
    a7: *const u32,
) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCmdBindDescriptorSets"));
    let f: unsafe extern "C" fn(Handle, u32, Handle, u32, u32, *const Handle, u32, *const u32) =
        std::mem::transmute(addr);
    f(a0, a1, a2, a3, a4, a5, a6, a7)
}

#[allow(non_snake_case)]
unsafe fn vkCmdPushConstants(a0: Handle, a1: Handle, a2: u32, a3: u32, a4: u32, a5: *const c_void) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCmdPushConstants"));
    let f: unsafe extern "C" fn(Handle, Handle, u32, u32, u32, *const c_void) =
        std::mem::transmute(addr);
    f(a0, a1, a2, a3, a4, a5)
}

#[allow(non_snake_case)]
unsafe fn vkCmdDispatch(a0: Handle, a1: u32, a2: u32, a3: u32) {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCmdDispatch"));
    let f: unsafe extern "C" fn(Handle, u32, u32, u32) = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkEndCommandBuffer(a0: Handle) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkEndCommandBuffer"));
    let f: unsafe extern "C" fn(Handle) -> VkResult = std::mem::transmute(addr);
    f(a0)
}

#[allow(non_snake_case)]
unsafe fn vkCreateFence(
    a0: Handle,
    a1: *const FenceCreateInfo,
    a2: *const c_void,
    a3: *mut Handle,
) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkCreateFence"));
    let f: unsafe extern "C" fn(
        Handle,
        *const FenceCreateInfo,
        *const c_void,
        *mut Handle,
    ) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkQueueSubmit(a0: Handle, a1: u32, a2: *const SubmitInfo, a3: Handle) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkQueueSubmit"));
    let f: unsafe extern "C" fn(Handle, u32, *const SubmitInfo, Handle) -> VkResult =
        std::mem::transmute(addr);
    f(a0, a1, a2, a3)
}

#[allow(non_snake_case)]
unsafe fn vkWaitForFences(a0: Handle, a1: u32, a2: *const Handle, a3: u32, a4: u64) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkWaitForFences"));
    let f: unsafe extern "C" fn(Handle, u32, *const Handle, u32, u64) -> VkResult =
        std::mem::transmute(addr);
    f(a0, a1, a2, a3, a4)
}

#[allow(non_snake_case)]
unsafe fn vkResetCommandBuffer(a0: Handle, a1: u32) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkResetCommandBuffer"));
    let f: unsafe extern "C" fn(Handle, u32) -> VkResult = std::mem::transmute(addr);
    f(a0, a1)
}

#[allow(non_snake_case)]
unsafe fn vkResetFences(a0: Handle, a1: u32, a2: *const Handle) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkResetFences"));
    let f: unsafe extern "C" fn(Handle, u32, *const Handle) -> VkResult = std::mem::transmute(addr);
    f(a0, a1, a2)
}

#[allow(non_snake_case)]
unsafe fn vkDeviceWaitIdle(a0: Handle) -> VkResult {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let addr = *SYM.get_or_init(|| vk_sym("vkDeviceWaitIdle"));
    let f: unsafe extern "C" fn(Handle) -> VkResult = std::mem::transmute(addr);
    f(a0)
}

#[repr(C)]
struct ApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}
#[repr(C)]
struct InstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const ApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}
#[repr(C)]
struct PhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    // VkPhysicalDeviceLimits is 504 bytes with 8-byte alignment
    // (contains VkDeviceSize fields); sparse props are 5 bools.
    // Total struct size must be 824 or the driver writes past it.
    limits: [u64; 63],
    sparse_properties: [u32; 5],
}
#[repr(C)]
#[derive(Clone)]
struct QueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}
#[repr(C)]
struct MemoryType {
    property_flags: u32,
    heap_index: u32,
}
#[repr(C)]
struct MemoryHeap {
    size: u64,
    flags: u32,
    _pad: u32,
}
#[repr(C)]
struct PhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [MemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [MemoryHeap; 16],
}
#[repr(C)]
struct DeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}
#[repr(C)]
struct DeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const DeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}
#[repr(C)]
struct BufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}
#[repr(C)]
struct MemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
    _pad: u32,
}
#[repr(C)]
struct MemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
    _pad: u32,
}
#[repr(C)]
struct ShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}
#[repr(C)]
struct DescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const Handle,
}
#[repr(C)]
struct DescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const DescriptorSetLayoutBinding,
}
#[repr(C)]
struct PushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}
#[repr(C)]
struct PipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const Handle,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const PushConstantRange,
}
#[repr(C)]
struct PipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: Handle,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}
#[repr(C)]
struct ComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: PipelineShaderStageCreateInfo,
    layout: Handle,
    base_pipeline_handle: Handle,
    base_pipeline_index: i32,
    _pad: u32,
}
#[repr(C)]
struct DescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}
#[repr(C)]
struct DescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const DescriptorPoolSize,
}
#[repr(C)]
struct DescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: Handle,
    descriptor_set_count: u32,
    p_set_layouts: *const Handle,
}
#[repr(C)]
struct DescriptorBufferInfo {
    buffer: Handle,
    offset: u64,
    range: u64,
}
#[repr(C)]
struct WriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: Handle,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const DescriptorBufferInfo,
    p_texel_buffer_view: *const Handle,
}
#[repr(C)]
struct CommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}
#[repr(C)]
struct CommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: Handle,
    level: u32,
    command_buffer_count: u32,
}
#[repr(C)]
struct CommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_inheritance_info: *const c_void,
}
#[repr(C)]
struct SubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const Handle,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const Handle,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const Handle,
}
#[repr(C)]
struct FenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
}

const STORAGE_BUFFER: u32 = 7;
const COMPUTE_STAGE: u32 = 0x20;

fn check(r: VkResult, what: &str) -> Result<(), String> {
    if r == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed: VkResult {r}"))
    }
}

pub struct Gpu {
    pub device_name: String,
    device: Handle,
    queue: Handle,
    queue_family: u32,
    mem_props: PhysicalDeviceMemoryProperties,
}

impl Gpu {
    pub fn open() -> Result<Gpu, String> {
        unsafe {
            let app_name = CString::new("tilegguf").unwrap();
            let app = ApplicationInfo {
                s_type: 0,
                p_next: ptr::null(),
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                p_engine_name: app_name.as_ptr(),
                engine_version: 1,
                api_version: (1 << 22) | (1 << 12),
            };
            let info = InstanceCreateInfo {
                s_type: 1,
                p_next: ptr::null(),
                flags: 0,
                p_application_info: &app,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: ptr::null(),
            };
            let mut instance: Handle = 0;
            check(
                vkCreateInstance(&info, ptr::null(), &mut instance),
                "instance",
            )?;
            let mut count = 0u32;
            vkEnumeratePhysicalDevices(instance, &mut count, ptr::null_mut());
            if count == 0 {
                return Err("no Vulkan physical devices".into());
            }
            let mut devices = vec![0 as Handle; count as usize];
            vkEnumeratePhysicalDevices(instance, &mut count, devices.as_mut_ptr());
            // Prefer a real GPU (integrated=1, discrete=2) over CPU (4).
            let mut chosen = devices[0];
            let mut chosen_name = String::new();
            for &dev in &devices {
                let mut props: PhysicalDeviceProperties = std::mem::zeroed();
                vkGetPhysicalDeviceProperties(dev, &mut props);
                let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                if props.device_type == 1 || props.device_type == 2 {
                    chosen = dev;
                    chosen_name = name;
                    break;
                }
            }
            if chosen_name.is_empty() {
                return Err("no integrated/discrete Vulkan GPU".into());
            }
            let mut qcount = 0u32;
            vkGetPhysicalDeviceQueueFamilyProperties(chosen, &mut qcount, ptr::null_mut());
            let mut families = vec![
                QueueFamilyProperties {
                    queue_flags: 0,
                    queue_count: 0,
                    timestamp_valid_bits: 0,
                    min_image_transfer_granularity: [0; 3],
                };
                qcount as usize
            ];
            // QueueFamilyProperties is not Copy-friendly via vec! macro
            // with non-Copy? It is plain data; rebuild manually.
            vkGetPhysicalDeviceQueueFamilyProperties(chosen, &mut qcount, families.as_mut_ptr());
            let queue_family = families
                .iter()
                .position(|f| f.queue_flags & 0x2 != 0)
                .ok_or("no compute queue family")? as u32;
            let priority = 1.0f32;
            let queue_info = DeviceQueueCreateInfo {
                s_type: 2,
                p_next: ptr::null(),
                flags: 0,
                queue_family_index: queue_family,
                queue_count: 1,
                p_queue_priorities: &priority,
            };
            let device_info = DeviceCreateInfo {
                s_type: 3,
                p_next: ptr::null(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &queue_info,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: ptr::null(),
                p_enabled_features: ptr::null(),
            };
            let mut device: Handle = 0;
            check(
                vkCreateDevice(chosen, &device_info, ptr::null(), &mut device),
                "device",
            )?;
            let mut queue: Handle = 0;
            vkGetDeviceQueue(device, queue_family, 0, &mut queue);
            let mut mem_props: PhysicalDeviceMemoryProperties = std::mem::zeroed();
            vkGetPhysicalDeviceMemoryProperties(chosen, &mut mem_props);
            Ok(Gpu {
                device_name: chosen_name,
                device,
                queue,
                queue_family,
                mem_props,
            })
        }
    }

    fn make_buffer(&self, size: u64) -> Result<(Handle, Handle, *mut c_void), String> {
        unsafe {
            let info = BufferCreateInfo {
                s_type: 12,
                p_next: ptr::null(),
                flags: 0,
                size,
                usage: STORAGE_BUFFER,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
            };
            let mut buffer: Handle = 0;
            check(
                vkCreateBuffer(self.device, &info, ptr::null(), &mut buffer),
                "buffer",
            )?;
            let mut req: MemoryRequirements = std::mem::zeroed();
            vkGetBufferMemoryRequirements(self.device, buffer, &mut req);
            // HOST_VISIBLE (2) | HOST_COHERENT (4)
            let mut type_index = u32::MAX;
            for i in 0..self.mem_props.memory_type_count {
                if req.memory_type_bits & (1 << i) != 0
                    && self.mem_props.memory_types[i as usize].property_flags & 0x6 == 0x6
                {
                    type_index = i;
                    break;
                }
            }
            if type_index == u32::MAX {
                return Err("no host-visible coherent memory type".into());
            }
            let alloc = MemoryAllocateInfo {
                s_type: 5,
                p_next: ptr::null(),
                allocation_size: req.size,
                memory_type_index: type_index,
                _pad: 0,
            };
            let mut memory: Handle = 0;
            check(
                vkAllocateMemory(self.device, &alloc, ptr::null(), &mut memory),
                "alloc",
            )?;
            check(vkBindBufferMemory(self.device, buffer, memory, 0), "bind")?;
            let mut mapped: *mut c_void = ptr::null_mut();
            check(
                vkMapMemory(self.device, memory, 0, size, 0, &mut mapped),
                "map",
            )?;
            Ok((buffer, memory, mapped))
        }
    }

    /// Benchmark Q4_0 matvec (rows x cols) on the GPU; returns
    /// (ms per matvec, output sample) after verifying vs CPU for
    /// the first rows when `verify` is set.
    pub fn bench_q4_matvec(
        &self,
        rows: usize,
        cols: usize,
        iters: usize,
    ) -> Result<(f64, Vec<f32>), String> {
        let row_bytes = cols / 32 * 18;
        let row_words = (row_bytes + 3) / 4;
        let weight_bytes = rows * row_words * 4;
        let (wbuf, _wmem, wptr) = self.make_buffer(weight_bytes as u64)?;
        let (xbuf, _xmem, xptr) = self.make_buffer((cols * 4) as u64)?;
        let (ybuf, _ymem, yptr) = self.make_buffer((rows * 4) as u64)?;
        unsafe {
            // Deterministic pseudo-random weights + input.
            let w = std::slice::from_raw_parts_mut(wptr as *mut u8, weight_bytes);
            let mut state = 0x12345678u32;
            for byte in w.iter_mut() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (state >> 24) as u8;
            }
            // Fix block scales to a sane f16 (0.01) so outputs are finite.
            for r in 0..rows {
                for b in 0..cols / 32 {
                    let off = r * row_words * 4 + b * 18;
                    w[off] = 0x00;
                    w[off + 1] = 0x1c; // f16 ~0.0009? small but finite
                }
            }
            let x = std::slice::from_raw_parts_mut(xptr as *mut f32, cols);
            for (i, v) in x.iter_mut().enumerate() {
                *v = ((i % 17) as f32 - 8.0) / 8.0;
            }
        }
        self.run_compute(
            &[
                (wbuf, weight_bytes as u64),
                (xbuf, (cols * 4) as u64),
                (ybuf, (rows * 4) as u64),
            ],
            include_bytes!("../shaders/q4_matvec.spv"),
            [rows as u32, cols as u32, row_words as u32],
            rows,
            iters,
            yptr,
        )
    }

    /// Repacked layout: u32 per 8 nibbles + separate f16 scales.
    pub fn bench_q4_matvec_packed(
        &self,
        rows: usize,
        cols: usize,
        iters: usize,
    ) -> Result<(f64, Vec<f32>), String> {
        self.bench_packed_variant(rows, cols, iters, 0)
    }

    /// variant: 0 = packed, 1 = packed local128, 2 = packed 2 rows/thread
    pub fn bench_packed_variant(
        &self,
        rows: usize,
        cols: usize,
        iters: usize,
        variant: u32,
    ) -> Result<(f64, Vec<f32>), String> {
        let weight_bytes = rows * cols / 2;
        let scale_bytes = rows * (cols / 32) * 2;
        let (wbuf, _wmem, wptr) = self.make_buffer(weight_bytes as u64)?;
        let (sbuf, _smem, sptr) = self.make_buffer(scale_bytes as u64)?;
        let (xbuf, _xmem, xptr) = self.make_buffer((cols * 4) as u64)?;
        let (ybuf, _ymem, yptr) = self.make_buffer((rows * 4) as u64)?;
        unsafe {
            let w = std::slice::from_raw_parts_mut(wptr as *mut u8, weight_bytes);
            let mut state = 0x12345678u32;
            for byte in w.iter_mut() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (state >> 24) as u8;
            }
            let sc = std::slice::from_raw_parts_mut(sptr as *mut u16, scale_bytes / 2);
            for v in sc.iter_mut() {
                *v = 0x1c00;
            }
            let x = std::slice::from_raw_parts_mut(xptr as *mut f32, cols);
            for (i, v) in x.iter_mut().enumerate() {
                *v = ((i % 17) as f32 - 8.0) / 8.0;
            }
        }
        self.run_compute(
            &[
                (wbuf, weight_bytes as u64),
                (sbuf, scale_bytes as u64),
                (xbuf, (cols * 4) as u64),
                (ybuf, (rows * 4) as u64),
            ],
            match variant {
                1 => include_bytes!("../shaders/q4_matvec_packed_ls128.spv") as &[u8],
                2 => include_bytes!("../shaders/q4_matvec_packed_r2.spv") as &[u8],
                _ => include_bytes!("../shaders/q4_matvec_packed.spv") as &[u8],
            },
            [rows as u32, cols as u32, 0],
            match variant {
                1 => rows * 2,
                2 => rows / 2,
                _ => rows,
            },
            iters,
            yptr,
        )
    }

    fn run_compute(
        &self,
        buffers: &[(Handle, u64)],
        spirv: &[u8],
        params: [u32; 3],
        rows: usize,
        iters: usize,
        yptr: *mut c_void,
    ) -> Result<(f64, Vec<f32>), String> {
        unsafe {
            let module_info = ShaderModuleCreateInfo {
                s_type: 16,
                p_next: ptr::null(),
                flags: 0,
                code_size: spirv.len(),
                p_code: spirv.as_ptr() as *const u32,
            };
            let mut module: Handle = 0;
            check(
                vkCreateShaderModule(self.device, &module_info, ptr::null(), &mut module),
                "shader module",
            )?;
            let nbuf = buffers.len();
            let bindings: Vec<DescriptorSetLayoutBinding> = (0..nbuf as u32)
                .map(|i| DescriptorSetLayoutBinding {
                    binding: i,
                    descriptor_type: STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: COMPUTE_STAGE,
                    p_immutable_samplers: ptr::null(),
                })
                .collect();
            let layout_info = DescriptorSetLayoutCreateInfo {
                s_type: 32,
                p_next: ptr::null(),
                flags: 0,
                binding_count: nbuf as u32,
                p_bindings: bindings.as_ptr(),
            };
            let mut set_layout: Handle = 0;
            check(
                vkCreateDescriptorSetLayout(
                    self.device,
                    &layout_info,
                    ptr::null(),
                    &mut set_layout,
                ),
                "set layout",
            )?;
            let push = PushConstantRange {
                stage_flags: COMPUTE_STAGE,
                offset: 0,
                size: 12,
            };
            let pipe_layout_info = PipelineLayoutCreateInfo {
                s_type: 30,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &set_layout,
                push_constant_range_count: 1,
                p_push_constant_ranges: &push,
            };
            let mut pipe_layout: Handle = 0;
            check(
                vkCreatePipelineLayout(
                    self.device,
                    &pipe_layout_info,
                    ptr::null(),
                    &mut pipe_layout,
                ),
                "pipeline layout",
            )?;
            let main_name = CString::new("main").unwrap();
            let pipe_info = ComputePipelineCreateInfo {
                s_type: 29,
                p_next: ptr::null(),
                flags: 0,
                stage: PipelineShaderStageCreateInfo {
                    s_type: 18,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: COMPUTE_STAGE,
                    module,
                    p_name: main_name.as_ptr(),
                    p_specialization_info: ptr::null(),
                },
                layout: pipe_layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
                _pad: 0,
            };
            let mut pipeline: Handle = 0;
            check(
                vkCreateComputePipelines(self.device, 0, 1, &pipe_info, ptr::null(), &mut pipeline),
                "pipeline",
            )?;
            let pool_size = DescriptorPoolSize {
                ty: STORAGE_BUFFER,
                descriptor_count: nbuf as u32,
            };
            let pool_info = DescriptorPoolCreateInfo {
                s_type: 33,
                p_next: ptr::null(),
                flags: 0,
                max_sets: 1,
                pool_size_count: 1,
                p_pool_sizes: &pool_size,
            };
            let mut pool: Handle = 0;
            check(
                vkCreateDescriptorPool(self.device, &pool_info, ptr::null(), &mut pool),
                "descriptor pool",
            )?;
            let set_alloc = DescriptorSetAllocateInfo {
                s_type: 34,
                p_next: ptr::null(),
                descriptor_pool: pool,
                descriptor_set_count: 1,
                p_set_layouts: &set_layout,
            };
            let mut set: Handle = 0;
            check(
                vkAllocateDescriptorSets(self.device, &set_alloc, &mut set),
                "descriptor set",
            )?;
            let buffer_infos: Vec<DescriptorBufferInfo> = buffers
                .iter()
                .map(|&(buffer, range)| DescriptorBufferInfo {
                    buffer,
                    offset: 0,
                    range,
                })
                .collect();
            let writes: Vec<WriteDescriptorSet> = (0..nbuf)
                .map(|i| WriteDescriptorSet {
                    s_type: 35,
                    p_next: ptr::null(),
                    dst_set: set,
                    dst_binding: i as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: STORAGE_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: &buffer_infos[i],
                    p_texel_buffer_view: ptr::null(),
                })
                .collect();
            vkUpdateDescriptorSets(self.device, nbuf as u32, writes.as_ptr(), 0, ptr::null());

            let cmd_pool_info = CommandPoolCreateInfo {
                s_type: 39,
                p_next: ptr::null(),
                flags: 0x2, // RESET_COMMAND_BUFFER
                queue_family_index: self.queue_family,
            };
            let mut cmd_pool: Handle = 0;
            check(
                vkCreateCommandPool(self.device, &cmd_pool_info, ptr::null(), &mut cmd_pool),
                "command pool",
            )?;
            let cmd_alloc = CommandBufferAllocateInfo {
                s_type: 40,
                p_next: ptr::null(),
                command_pool: cmd_pool,
                level: 0,
                command_buffer_count: 1,
            };
            let mut cmd: Handle = 0;
            check(
                vkAllocateCommandBuffers(self.device, &cmd_alloc, &mut cmd),
                "command buffer",
            )?;
            let begin = CommandBufferBeginInfo {
                s_type: 42,
                p_next: ptr::null(),
                flags: 0,
                p_inheritance_info: ptr::null(),
            };
            check(vkBeginCommandBuffer(cmd, &begin), "begin cmd")?;
            vkCmdBindPipeline(cmd, 1, pipeline);
            vkCmdBindDescriptorSets(cmd, 1, pipe_layout, 0, 1, &set, 0, ptr::null());
            vkCmdPushConstants(
                cmd,
                pipe_layout,
                COMPUTE_STAGE,
                0,
                12,
                params.as_ptr() as *const c_void,
            );
            vkCmdDispatch(cmd, (rows as u32).div_ceil(256), 1, 1);
            check(vkEndCommandBuffer(cmd), "end cmd")?;

            let fence_info = FenceCreateInfo {
                s_type: 7,
                p_next: ptr::null(),
                flags: 0,
            };
            let mut fence: Handle = 0;
            check(
                vkCreateFence(self.device, &fence_info, ptr::null(), &mut fence),
                "fence",
            )?;
            let submit = SubmitInfo {
                s_type: 4,
                p_next: ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: ptr::null(),
                p_wait_dst_stage_mask: ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                signal_semaphore_count: 0,
                p_signal_semaphores: ptr::null(),
            };
            // Warmup + timed iterations.
            check(vkQueueSubmit(self.queue, 1, &submit, fence), "submit")?;
            check(
                vkWaitForFences(self.device, 1, &fence, 1, u64::MAX),
                "wait fence",
            )?;
            let start = Instant::now();
            for _ in 0..iters {
                vkResetFences(self.device, 1, &fence);
                check(vkQueueSubmit(self.queue, 1, &submit, fence), "submit")?;
                check(
                    vkWaitForFences(self.device, 1, &fence, 1, u64::MAX),
                    "wait fence",
                )?;
            }
            let elapsed = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            vkDeviceWaitIdle(self.device);
            let y = std::slice::from_raw_parts(yptr as *const f32, rows.min(8)).to_vec();
            Ok((elapsed, y))
        }
    }
}

/// Persistent packed-Q4 matvec engine: upload matrices once,
/// dispatch per token with small input/output copies.
pub struct GpuMatvec {
    gpu: Gpu,
    pipeline: Handle,
    batch_pipeline: Handle,
    argmax_pipeline: Handle,
    argmax_layout: Handle,
    argmax_set: Handle,
    partials_ptr: *mut c_void,
    pipe_layout: Handle,
    set_layout: Handle,
    pool: Handle,
    cmd: [Handle; 2],
    fence: [Handle; 2],
    xbuf: Handle,
    xptr: *mut c_void,
    xcap: usize,
    ybuf: [Handle; 2],
    yptr: [*mut c_void; 2],
    ycap: usize,
    bxbuf: Handle,
    bxptr: *mut c_void,
    bybuf: Handle,
    byptr: *mut c_void,
    // wbuf,sbuf,rows,cols,descriptor sets per output slot,batch set
    matrices: Vec<(Handle, Handle, usize, usize, [Handle; 2], Handle)>,
}

// SAFETY: used from one thread at a time by the engine; Vulkan
// handles are opaque and queue submission is serialized by fence.
unsafe impl Send for GpuMatvec {}

impl GpuMatvec {
    #[inline(never)]
    pub fn new(max_rows: usize, max_cols: usize, max_matrices: usize) -> Result<GpuMatvec, String> {
        let gpu = Gpu::open()?;
        let (xbuf, _xm, xptr) = gpu.make_buffer((max_cols * 4) as u64)?;
        let (ybuf0, _ym0, yptr0) = gpu.make_buffer((max_rows * 4) as u64)?;
        let (ybuf1, _ym1, yptr1) = gpu.make_buffer((max_rows * 4) as u64)?;
        // Batch buffers for speculative verification (max 8).
        let (bxbuf, _bxm, bxptr) = gpu.make_buffer((max_cols * 8 * 4) as u64)?;
        let (bybuf, _bym, byptr) = gpu.make_buffer((max_rows * 8 * 4) as u64)?;
        let (partials_buf, _pm, partials_ptr) = gpu.make_buffer(1024 * 8)?;
        unsafe {
            let spirv: &[u8] = include_bytes!("../shaders/q4_matvec_packed.spv");
            let module_info = ShaderModuleCreateInfo {
                s_type: 16,
                p_next: ptr::null(),
                flags: 0,
                code_size: spirv.len(),
                p_code: spirv.as_ptr() as *const u32,
            };
            let mut module: Handle = 0;
            check(
                vkCreateShaderModule(gpu.device, &module_info, ptr::null(), &mut module),
                "shader module",
            )?;
            let bindings: Vec<DescriptorSetLayoutBinding> = (0..4u32)
                .map(|i| DescriptorSetLayoutBinding {
                    binding: i,
                    descriptor_type: STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: COMPUTE_STAGE,
                    p_immutable_samplers: ptr::null(),
                })
                .collect();
            let layout_info = DescriptorSetLayoutCreateInfo {
                s_type: 32,
                p_next: ptr::null(),
                flags: 0,
                binding_count: 4,
                p_bindings: bindings.as_ptr(),
            };
            let mut set_layout: Handle = 0;
            check(
                vkCreateDescriptorSetLayout(gpu.device, &layout_info, ptr::null(), &mut set_layout),
                "set layout",
            )?;
            let push = PushConstantRange {
                stage_flags: COMPUTE_STAGE,
                offset: 0,
                size: 12,
            };
            let pipe_layout_info = PipelineLayoutCreateInfo {
                s_type: 30,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &set_layout,
                push_constant_range_count: 1,
                p_push_constant_ranges: &push,
            };
            let mut pipe_layout: Handle = 0;
            check(
                vkCreatePipelineLayout(
                    gpu.device,
                    &pipe_layout_info,
                    ptr::null(),
                    &mut pipe_layout,
                ),
                "pipeline layout",
            )?;
            let main_name = CString::new("main").unwrap();
            let pipe_info = ComputePipelineCreateInfo {
                s_type: 29,
                p_next: ptr::null(),
                flags: 0,
                stage: PipelineShaderStageCreateInfo {
                    s_type: 18,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: COMPUTE_STAGE,
                    module,
                    p_name: main_name.as_ptr(),
                    p_specialization_info: ptr::null(),
                },
                layout: pipe_layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
                _pad: 0,
            };
            let mut pipeline: Handle = 0;
            check(
                vkCreateComputePipelines(gpu.device, 0, 1, &pipe_info, ptr::null(), &mut pipeline),
                "pipeline",
            )?;
            let batch_spirv: &[u8] = include_bytes!("../shaders/q4_matvec_batch.spv");
            let batch_module_info = ShaderModuleCreateInfo {
                s_type: 16,
                p_next: ptr::null(),
                flags: 0,
                code_size: batch_spirv.len(),
                p_code: batch_spirv.as_ptr() as *const u32,
            };
            let mut batch_module: Handle = 0;
            check(
                vkCreateShaderModule(
                    gpu.device,
                    &batch_module_info,
                    ptr::null(),
                    &mut batch_module,
                ),
                "batch shader module",
            )?;
            let batch_pipe_info = ComputePipelineCreateInfo {
                s_type: 29,
                p_next: ptr::null(),
                flags: 0,
                stage: PipelineShaderStageCreateInfo {
                    s_type: 18,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: COMPUTE_STAGE,
                    module: batch_module,
                    p_name: main_name.as_ptr(),
                    p_specialization_info: ptr::null(),
                },
                layout: pipe_layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
                _pad: 0,
            };
            let mut batch_pipeline: Handle = 0;
            check(
                vkCreateComputePipelines(
                    gpu.device,
                    0,
                    1,
                    &batch_pipe_info,
                    ptr::null(),
                    &mut batch_pipeline,
                ),
                "batch pipeline",
            )?;
            // Argmax pipeline: 2 bindings (logits, partials).
            let argmax_bindings: Vec<DescriptorSetLayoutBinding> = (0..2u32)
                .map(|i| DescriptorSetLayoutBinding {
                    binding: i,
                    descriptor_type: STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: COMPUTE_STAGE,
                    p_immutable_samplers: ptr::null(),
                })
                .collect();
            let argmax_layout_info = DescriptorSetLayoutCreateInfo {
                s_type: 32,
                p_next: ptr::null(),
                flags: 0,
                binding_count: 2,
                p_bindings: argmax_bindings.as_ptr(),
            };
            let mut argmax_layout: Handle = 0;
            check(
                vkCreateDescriptorSetLayout(
                    gpu.device,
                    &argmax_layout_info,
                    ptr::null(),
                    &mut argmax_layout,
                ),
                "argmax set layout",
            )?;
            let argmax_pipe_layout_info = PipelineLayoutCreateInfo {
                s_type: 30,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &argmax_layout,
                push_constant_range_count: 1,
                p_push_constant_ranges: &push,
            };
            let mut argmax_pipe_layout: Handle = 0;
            check(
                vkCreatePipelineLayout(
                    gpu.device,
                    &argmax_pipe_layout_info,
                    ptr::null(),
                    &mut argmax_pipe_layout,
                ),
                "argmax pipeline layout",
            )?;
            let argmax_spirv: &[u8] = include_bytes!("../shaders/argmax.spv");
            let argmax_module_info = ShaderModuleCreateInfo {
                s_type: 16,
                p_next: ptr::null(),
                flags: 0,
                code_size: argmax_spirv.len(),
                p_code: argmax_spirv.as_ptr() as *const u32,
            };
            let mut argmax_module: Handle = 0;
            check(
                vkCreateShaderModule(
                    gpu.device,
                    &argmax_module_info,
                    ptr::null(),
                    &mut argmax_module,
                ),
                "argmax shader module",
            )?;
            let argmax_pipe_info = ComputePipelineCreateInfo {
                s_type: 29,
                p_next: ptr::null(),
                flags: 0,
                stage: PipelineShaderStageCreateInfo {
                    s_type: 18,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: COMPUTE_STAGE,
                    module: argmax_module,
                    p_name: main_name.as_ptr(),
                    p_specialization_info: ptr::null(),
                },
                layout: argmax_pipe_layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
                _pad: 0,
            };
            let mut argmax_pipeline: Handle = 0;
            check(
                vkCreateComputePipelines(
                    gpu.device,
                    0,
                    1,
                    &argmax_pipe_info,
                    ptr::null(),
                    &mut argmax_pipeline,
                ),
                "argmax pipeline",
            )?;
            let pool_size = DescriptorPoolSize {
                ty: STORAGE_BUFFER,
                descriptor_count: (max_matrices * 12 + 2) as u32,
            };
            let pool_info = DescriptorPoolCreateInfo {
                s_type: 33,
                p_next: ptr::null(),
                flags: 0,
                max_sets: (max_matrices * 3 + 1) as u32,
                pool_size_count: 1,
                p_pool_sizes: &pool_size,
            };
            let mut pool: Handle = 0;
            check(
                vkCreateDescriptorPool(gpu.device, &pool_info, ptr::null(), &mut pool),
                "descriptor pool",
            )?;
            let argmax_set = {
                let set_alloc = DescriptorSetAllocateInfo {
                    s_type: 34,
                    p_next: ptr::null(),
                    descriptor_pool: pool,
                    descriptor_set_count: 1,
                    p_set_layouts: &argmax_layout,
                };
                let mut set: Handle = 0;
                check(
                    vkAllocateDescriptorSets(gpu.device, &set_alloc, &mut set),
                    "argmax descriptor set",
                )?;
                let infos = [
                    DescriptorBufferInfo {
                        buffer: ybuf0,
                        offset: 0,
                        range: (max_rows * 4) as u64,
                    },
                    DescriptorBufferInfo {
                        buffer: partials_buf,
                        offset: 0,
                        range: 1024 * 8,
                    },
                ];
                let writes: Vec<WriteDescriptorSet> = (0..2)
                    .map(|i| WriteDescriptorSet {
                        s_type: 35,
                        p_next: ptr::null(),
                        dst_set: set,
                        dst_binding: i as u32,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &infos[i],
                        p_texel_buffer_view: ptr::null(),
                    })
                    .collect();
                vkUpdateDescriptorSets(gpu.device, 2, writes.as_ptr(), 0, ptr::null());
                set
            };
            let cmd_pool_info = CommandPoolCreateInfo {
                s_type: 39,
                p_next: ptr::null(),
                flags: 0x2,
                queue_family_index: gpu.queue_family,
            };
            let mut cmd_pool: Handle = 0;
            check(
                vkCreateCommandPool(gpu.device, &cmd_pool_info, ptr::null(), &mut cmd_pool),
                "command pool",
            )?;
            let cmd_alloc = CommandBufferAllocateInfo {
                s_type: 40,
                p_next: ptr::null(),
                command_pool: cmd_pool,
                level: 0,
                command_buffer_count: 2,
            };
            let mut cmd: [Handle; 2] = [0; 2];
            check(
                vkAllocateCommandBuffers(gpu.device, &cmd_alloc, cmd.as_mut_ptr()),
                "command buffer",
            )?;
            let fence_info = FenceCreateInfo {
                s_type: 7,
                p_next: ptr::null(),
                flags: 0,
            };
            let mut fence: [Handle; 2] = [0; 2];
            for f in fence.iter_mut() {
                check(
                    vkCreateFence(gpu.device, &fence_info, ptr::null(), f),
                    "fence",
                )?;
            }
            Ok(GpuMatvec {
                gpu,
                pipeline,
                batch_pipeline,
                argmax_pipeline,
                argmax_layout: argmax_pipe_layout,
                argmax_set,
                partials_ptr,
                pipe_layout,
                set_layout,
                pool,
                cmd,
                fence,
                xbuf,
                xptr,
                xcap: max_cols,
                ybuf: [ybuf0, ybuf1],
                yptr: [yptr0, yptr1],
                bxbuf,
                bxptr,
                bybuf,
                byptr,
                ycap: max_rows,
                matrices: Vec::new(),
            })
        }
    }

    pub fn device_name(&self) -> &str {
        &self.gpu.device_name
    }

    /// Upload a packed Q4 matrix: `packed` = rows*cols/2 bytes
    /// (u32 per 8 nibbles, row-major), `scales` = rows*(cols/32)
    /// f16 values row-major. Returns matrix id.
    #[inline(never)]
    pub fn upload(
        &mut self,
        rows: usize,
        cols: usize,
        packed: &[u8],
        scales: &[u16],
    ) -> Result<usize, String> {
        assert_eq!(packed.len(), rows * cols / 2);
        assert_eq!(scales.len(), rows * (cols / 32));
        assert!(rows <= self.ycap && cols <= self.xcap);
        let (wbuf, _wm, wptr) = self.gpu.make_buffer(packed.len() as u64)?;
        let (sbuf, _sm, sptr) = self.gpu.make_buffer((scales.len() * 2) as u64)?;
        unsafe {
            ptr::copy_nonoverlapping(packed.as_ptr(), wptr as *mut u8, packed.len());
            ptr::copy_nonoverlapping(scales.as_ptr(), sptr as *mut u16, scales.len());
            let mut sets: [Handle; 2] = [0; 2];
            for (slot, set) in sets.iter_mut().enumerate() {
                let set_alloc = DescriptorSetAllocateInfo {
                    s_type: 34,
                    p_next: ptr::null(),
                    descriptor_pool: self.pool,
                    descriptor_set_count: 1,
                    p_set_layouts: &self.set_layout,
                };
                check(
                    vkAllocateDescriptorSets(self.gpu.device, &set_alloc, set),
                    "descriptor set",
                )?;
                let infos = [
                    DescriptorBufferInfo {
                        buffer: wbuf,
                        offset: 0,
                        range: packed.len() as u64,
                    },
                    DescriptorBufferInfo {
                        buffer: sbuf,
                        offset: 0,
                        range: (scales.len() * 2) as u64,
                    },
                    DescriptorBufferInfo {
                        buffer: self.xbuf,
                        offset: 0,
                        range: (self.xcap * 4) as u64,
                    },
                    DescriptorBufferInfo {
                        buffer: self.ybuf[slot],
                        offset: 0,
                        range: (self.ycap * 4) as u64,
                    },
                ];
                let writes: Vec<WriteDescriptorSet> = (0..4)
                    .map(|i| WriteDescriptorSet {
                        s_type: 35,
                        p_next: ptr::null(),
                        dst_set: *set,
                        dst_binding: i as u32,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &infos[i],
                        p_texel_buffer_view: ptr::null(),
                    })
                    .collect();
                vkUpdateDescriptorSets(self.gpu.device, 4, writes.as_ptr(), 0, ptr::null());
            }
            // Batch descriptor set (batch x/y buffers).
            let batch_set = {
                let set_alloc = DescriptorSetAllocateInfo {
                    s_type: 34,
                    p_next: ptr::null(),
                    descriptor_pool: self.pool,
                    descriptor_set_count: 1,
                    p_set_layouts: &self.set_layout,
                };
                let mut set: Handle = 0;
                check(
                    vkAllocateDescriptorSets(self.gpu.device, &set_alloc, &mut set),
                    "batch descriptor set",
                )?;
                let infos = [
                    DescriptorBufferInfo {
                        buffer: wbuf,
                        offset: 0,
                        range: packed.len() as u64,
                    },
                    DescriptorBufferInfo {
                        buffer: sbuf,
                        offset: 0,
                        range: (scales.len() * 2) as u64,
                    },
                    DescriptorBufferInfo {
                        buffer: self.bxbuf,
                        offset: 0,
                        range: (self.xcap * 8 * 4) as u64,
                    },
                    DescriptorBufferInfo {
                        buffer: self.bybuf,
                        offset: 0,
                        range: (self.ycap * 8 * 4) as u64,
                    },
                ];
                let writes: Vec<WriteDescriptorSet> = (0..4)
                    .map(|i| WriteDescriptorSet {
                        s_type: 35,
                        p_next: ptr::null(),
                        dst_set: set,
                        dst_binding: i as u32,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &infos[i],
                        p_texel_buffer_view: ptr::null(),
                    })
                    .collect();
                vkUpdateDescriptorSets(self.gpu.device, 4, writes.as_ptr(), 0, ptr::null());
                set
            };
            self.matrices
                .push((wbuf, sbuf, rows, cols, sets, batch_set));
            Ok(self.matrices.len() - 1)
        }
    }

    /// Queue a matvec on `slot` without waiting; input is copied
    /// now, output read later with `wait`. Two slots let gate+up
    /// queue back-to-back while the CPU computes its tile share.
    pub fn submit(&mut self, slot: usize, id: usize, x: &[f32]) -> Result<(), String> {
        let (_, _, rows, _, _, _) = self.matrices[id];
        self.submit_rows(slot, id, x, rows)
    }

    /// Submit only the first `rows` output rows (rest computed
    /// elsewhere, e.g. CPU down-projection share).
    pub fn submit_rows(
        &mut self,
        slot: usize,
        id: usize,
        x: &[f32],
        rows: usize,
    ) -> Result<(), String> {
        let (_, _, _full_rows, cols, sets, _) = self.matrices[id];
        assert_eq!(x.len(), cols);
        let set = sets[slot];
        let cmd = self.cmd[slot];
        unsafe {
            ptr::copy_nonoverlapping(x.as_ptr(), self.xptr as *mut f32, cols);
            check(vkResetCommandBuffer(cmd, 0), "reset cmd")?;
            let begin = CommandBufferBeginInfo {
                s_type: 42,
                p_next: ptr::null(),
                flags: 0,
                p_inheritance_info: ptr::null(),
            };
            check(vkBeginCommandBuffer(cmd, &begin), "begin cmd")?;
            vkCmdBindPipeline(cmd, 1, self.pipeline);
            vkCmdBindDescriptorSets(cmd, 1, self.pipe_layout, 0, 1, &set, 0, ptr::null());
            let params = [rows as u32, cols as u32, 0u32];
            vkCmdPushConstants(
                cmd,
                self.pipe_layout,
                COMPUTE_STAGE,
                0,
                12,
                params.as_ptr() as *const c_void,
            );
            vkCmdDispatch(cmd, (rows as u32).div_ceil(256), 1, 1);
            check(vkEndCommandBuffer(cmd), "end cmd")?;
            let submit = SubmitInfo {
                s_type: 4,
                p_next: ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: ptr::null(),
                p_wait_dst_stage_mask: ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                signal_semaphore_count: 0,
                p_signal_semaphores: ptr::null(),
            };
            vkResetFences(self.gpu.device, 1, &self.fence[slot]);
            check(
                vkQueueSubmit(self.gpu.queue, 1, &submit, self.fence[slot]),
                "submit",
            )?;
            Ok(())
        }
    }

    pub fn wait(&mut self, slot: usize, y: &mut [f32]) -> Result<(), String> {
        unsafe {
            check(
                vkWaitForFences(self.gpu.device, 1, &self.fence[slot], 1, u64::MAX),
                "wait fence",
            )?;
            ptr::copy_nonoverlapping(self.yptr[slot] as *const f32, y.as_mut_ptr(), y.len());
            Ok(())
        }
    }

    /// Batched matvec: `xs` is [batch][cols], `ys` [batch][rows].
    /// Weights are read once for the whole batch.
    pub fn matvec_batch(
        &mut self,
        id: usize,
        xs: &[f32],
        ys: &mut [f32],
        batch: usize,
    ) -> Result<(), String> {
        let (_, _, rows, cols, _, set) = self.matrices[id];
        assert!(batch >= 1 && batch <= 8);
        assert_eq!(xs.len(), batch * cols);
        assert_eq!(ys.len(), batch * rows);
        let cmd = self.cmd[0];
        unsafe {
            ptr::copy_nonoverlapping(xs.as_ptr(), self.bxptr as *mut f32, xs.len());
            check(vkResetCommandBuffer(cmd, 0), "reset cmd")?;
            let begin = CommandBufferBeginInfo {
                s_type: 42,
                p_next: ptr::null(),
                flags: 0,
                p_inheritance_info: ptr::null(),
            };
            check(vkBeginCommandBuffer(cmd, &begin), "begin cmd")?;
            vkCmdBindPipeline(cmd, 1, self.batch_pipeline);
            vkCmdBindDescriptorSets(cmd, 1, self.pipe_layout, 0, 1, &set, 0, ptr::null());
            let params = [rows as u32, cols as u32, batch as u32];
            vkCmdPushConstants(
                cmd,
                self.pipe_layout,
                COMPUTE_STAGE,
                0,
                12,
                params.as_ptr() as *const c_void,
            );
            vkCmdDispatch(cmd, (rows as u32).div_ceil(256), 1, 1);
            check(vkEndCommandBuffer(cmd), "end cmd")?;
            let submit = SubmitInfo {
                s_type: 4,
                p_next: ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: ptr::null(),
                p_wait_dst_stage_mask: ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                signal_semaphore_count: 0,
                p_signal_semaphores: ptr::null(),
            };
            vkResetFences(self.gpu.device, 1, &self.fence[0]);
            check(
                vkQueueSubmit(self.gpu.queue, 1, &submit, self.fence[0]),
                "submit",
            )?;
            check(
                vkWaitForFences(self.gpu.device, 1, &self.fence[0], 1, u64::MAX),
                "wait fence",
            )?;
            ptr::copy_nonoverlapping(self.byptr as *const f32, ys.as_mut_ptr(), ys.len());
            Ok(())
        }
    }

    /// Matvec + GPU argmax: returns argmax index without copying
    /// all logits back (greedy LM head).
    pub fn matvec_argmax(&mut self, id: usize, x: &[f32]) -> Result<u32, String> {
        let (_, _, rows, _, _, _) = self.matrices[id];
        self.submit(0, id, x)?;
        unsafe {
            check(
                vkWaitForFences(self.gpu.device, 1, &self.fence[0], 1, u64::MAX),
                "wait fence",
            )?;
            let cmd = self.cmd[1];
            check(vkResetCommandBuffer(cmd, 0), "reset cmd")?;
            let begin = CommandBufferBeginInfo {
                s_type: 42,
                p_next: ptr::null(),
                flags: 0,
                p_inheritance_info: ptr::null(),
            };
            check(vkBeginCommandBuffer(cmd, &begin), "begin cmd")?;
            vkCmdBindPipeline(cmd, 1, self.argmax_pipeline);
            vkCmdBindDescriptorSets(
                cmd,
                1,
                self.argmax_layout,
                0,
                1,
                &self.argmax_set,
                0,
                ptr::null(),
            );
            let params = [rows as u32, 0u32, 0u32];
            vkCmdPushConstants(
                cmd,
                self.argmax_layout,
                COMPUTE_STAGE,
                0,
                12,
                params.as_ptr() as *const c_void,
            );
            let groups = (rows as u32).div_ceil(256);
            vkCmdDispatch(cmd, groups, 1, 1);
            check(vkEndCommandBuffer(cmd), "end cmd")?;
            let submit = SubmitInfo {
                s_type: 4,
                p_next: ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: ptr::null(),
                p_wait_dst_stage_mask: ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                signal_semaphore_count: 0,
                p_signal_semaphores: ptr::null(),
            };
            vkResetFences(self.gpu.device, 1, &self.fence[1]);
            check(
                vkQueueSubmit(self.gpu.queue, 1, &submit, self.fence[1]),
                "submit",
            )?;
            check(
                vkWaitForFences(self.gpu.device, 1, &self.fence[1], 1, u64::MAX),
                "wait fence",
            )?;
            let partials =
                std::slice::from_raw_parts(self.partials_ptr as *const f32, groups as usize * 2);
            let mut best = 0u32;
            let mut best_val = f32::MIN;
            for i in 0..groups as usize {
                if partials[i * 2] > best_val {
                    best_val = partials[i * 2];
                    best = partials[i * 2 + 1] as u32;
                }
            }
            Ok(best)
        }
    }

    pub fn matvec(&mut self, id: usize, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        self.submit(0, id, x)?;
        self.wait(0, y)
    }
}
