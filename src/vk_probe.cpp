#include "qwen4/vk_probe.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace qwen4 {
namespace {

std::string fmt_vk_version(uint32_t v) {
    std::ostringstream oss;
    oss << VK_API_VERSION_MAJOR(v) << "." << VK_API_VERSION_MINOR(v) << "." << VK_API_VERSION_PATCH(v);
    return oss.str();
}

std::string fmt_device_type(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "INTEGRATED_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "DISCRETE_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "VIRTUAL_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "CPU";
        default:                                     return "OTHER";
    }
}

std::string fmt_component_type(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR:        return "F16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR:        return "F32";
        case VK_COMPONENT_TYPE_FLOAT64_KHR:        return "F64";
        case VK_COMPONENT_TYPE_SINT8_KHR:          return "I8";
        case VK_COMPONENT_TYPE_SINT16_KHR:         return "I16";
        case VK_COMPONENT_TYPE_SINT32_KHR:         return "I32";
        case VK_COMPONENT_TYPE_SINT64_KHR:         return "I64";
        case VK_COMPONENT_TYPE_UINT8_KHR:          return "U8";
        case VK_COMPONENT_TYPE_UINT16_KHR:         return "U16";
        case VK_COMPONENT_TYPE_UINT32_KHR:         return "U32";
        case VK_COMPONENT_TYPE_UINT64_KHR:         return "U64";
#ifdef VK_COMPONENT_TYPE_BFLOAT16_KHR
        case VK_COMPONENT_TYPE_BFLOAT16_KHR:       return "BF16";
#endif
#ifdef VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT
        case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT:    return "FP8_E4M3";
#endif
#ifdef VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT
        case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT:    return "FP8_E5M2";
#endif
        default:
            return "TYPE(" + std::to_string(static_cast<int>(t)) + ")";
    }
}

std::string fmt_scope(VkScopeKHR s) {
    switch (s) {
        case VK_SCOPE_DEVICE_KHR:      return "Device";
        case VK_SCOPE_WORKGROUP_KHR:   return "Workgroup";
        case VK_SCOPE_SUBGROUP_KHR:    return "Subgroup";
        case VK_SCOPE_QUEUE_FAMILY_KHR:return "QueueFamily";
        default:                       return "Scope(" + std::to_string(static_cast<int>(s)) + ")";
    }
}

std::string fmt_mib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return oss.str();
}

std::string fmt_gib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB";
    return oss.str();
}

} // namespace

bool VkProbeResult::has_rebar_device_local_host_visible() const {
    for (const auto& mt : memory_types) {
        const uint32_t rebar_bits = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if ((mt.property_flags & rebar_bits) == rebar_bits) {
            if (mt.heap_index < heaps.size() && heaps[mt.heap_index].size_bytes >= (1ull << 30)) {
                return true;
            }
        }
    }
    return false;
}

uint64_t VkProbeResult::device_local_vram_size() const {
    uint64_t best = 0;
    for (const auto& h : heaps) {
        if (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            best = std::max(best, h.size_bytes);
        }
    }
    return best;
}

uint64_t VkProbeResult::device_local_vram_budget() const {
    uint64_t best = 0;
    for (const auto& h : heaps) {
        if (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            best = std::max(best, h.budget_bytes ? h.budget_bytes : h.size_bytes);
        }
    }
    return best;
}

VkProbeResult probe_vulkan_device(int preferred_device_index) {
    VkProbeResult out;

    uint32_t inst_ver = VK_API_VERSION_1_0;
    if (auto fn = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"))) {
        fn(&inst_ver);
    }
    out.instance_api_version = inst_ver;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "qwen4_inspect";
    app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.pEngineName = "qwen4-vk";
    app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion = inst_ver >= VK_API_VERSION_1_4 ? VK_API_VERSION_1_4 : inst_ver;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ici, nullptr, &instance);
    if (r != VK_SUCCESS) {
        out.error = "vkCreateInstance failed with VkResult=" + std::to_string(static_cast<int>(r));
        return out;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
    if (dev_count == 0) {
        vkDestroyInstance(instance, nullptr);
        out.error = "vkEnumeratePhysicalDevices found 0 Vulkan devices";
        return out;
    }

    std::vector<VkPhysicalDevice> devices(dev_count);
    vkEnumeratePhysicalDevices(instance, &dev_count, devices.data());

    VkPhysicalDevice chosen = devices[0];
    if (preferred_device_index >= 0 && static_cast<uint32_t>(preferred_device_index) < dev_count) {
        chosen = devices[preferred_device_index];
    } else {
        for (VkPhysicalDevice d : devices) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                chosen = d;
                break;
            }
        }
    }

    // Enumerate extensions
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(chosen, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(chosen, nullptr, &ext_count, exts.data());
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
            out.ext_memory_budget = true;
        }
        if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
            out.khr_cooperative_matrix = true;
        }
    }

    // Properties2 chain
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coop_props{};
    coop_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;

    VkPhysicalDeviceVulkan13Properties vk13_props{};
    vk13_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    vk13_props.pNext = out.khr_cooperative_matrix ? &coop_props : nullptr;

    VkPhysicalDeviceVulkan12Properties vk12_props{};
    vk12_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
    vk12_props.pNext = &vk13_props;

    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = &vk12_props;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(chosen, &props2);

    const auto& p = props2.properties;
    out.device_api_version = p.apiVersion;
    out.driver_version = p.driverVersion;
    out.vendor_id = p.vendorID;
    out.device_id = p.deviceID;
    out.device_name = p.deviceName;
    out.device_type = fmt_device_type(p.deviceType);
    out.driver_name = vk12_props.driverName;
    out.driver_info = vk12_props.driverInfo;
    {
        const auto& cv = vk12_props.conformanceVersion;
        out.conformance_version = std::to_string(cv.major) + "." + std::to_string(cv.minor) + "." +
                                  std::to_string(cv.subminor) + "." + std::to_string(cv.patch);
    }

    out.default_subgroup_size = sg_props.subgroupSize;
    out.min_subgroup_size = vk13_props.minSubgroupSize;
    out.max_subgroup_size = vk13_props.maxSubgroupSize;
    out.subgroup_arithmetic = (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    out.subgroup_shuffle    = (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    out.subgroup_vote       = (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT) != 0;
    out.subgroup_ballot     = (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0;

    out.int8_dot_unsigned_accel = vk13_props.integerDotProduct8BitUnsignedAccelerated != 0;
    out.int8_dot_signed_accel   = vk13_props.integerDotProduct8BitSignedAccelerated != 0;
    out.int8_dot_mixed_accel    = vk13_props.integerDotProduct8BitMixedSignednessAccelerated != 0;

    out.max_compute_shared_memory = p.limits.maxComputeSharedMemorySize;
    out.max_compute_workgroup_invocations = p.limits.maxComputeWorkGroupInvocations;
    out.max_compute_workgroup_size[0] = p.limits.maxComputeWorkGroupSize[0];
    out.max_compute_workgroup_size[1] = p.limits.maxComputeWorkGroupSize[1];
    out.max_compute_workgroup_size[2] = p.limits.maxComputeWorkGroupSize[2];
    out.max_push_constants_size = p.limits.maxPushConstantsSize;
    out.max_storage_buffer_range = p.limits.maxStorageBufferRange;
    out.max_memory_allocation_size = vk13_props.maxBufferSize; // Vulkan 1.1/1.3 buffer cap
    out.max_buffer_size = vk13_props.maxBufferSize;

    // Features2 chain
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat{};
    coop_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    VkPhysicalDeviceVulkan13Features vk13_feat{};
    vk13_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13_feat.pNext = out.khr_cooperative_matrix ? &coop_feat : nullptr;

    VkPhysicalDeviceVulkan12Features vk12_feat{};
    vk12_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12_feat.pNext = &vk13_feat;

    VkPhysicalDeviceVulkan11Features vk11_feat{};
    vk11_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    vk11_feat.pNext = &vk12_feat;

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &vk11_feat;
    vkGetPhysicalDeviceFeatures2(chosen, &feat2);

    out.subgroup_size_control = vk13_feat.subgroupSizeControl != 0;
    out.compute_full_subgroups = vk13_feat.computeFullSubgroups != 0;
    out.shader_float16 = vk12_feat.shaderFloat16 != 0;
    out.shader_int8 = vk12_feat.shaderInt8 != 0;
    out.storage_buffer_16bit = vk11_feat.storageBuffer16BitAccess != 0;
    out.storage_buffer_8bit = vk12_feat.storageBuffer8BitAccess != 0;
    if (out.khr_cooperative_matrix) {
        out.coop_matrix_feature = coop_feat.cooperativeMatrix != 0;
        out.coop_matrix_robust_buffer = coop_feat.cooperativeMatrixRobustBufferAccess != 0;
    }

    // Memory properties + VK_EXT_memory_budget
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_props{};
    budget_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;

    VkPhysicalDeviceMemoryProperties2 mem2{};
    mem2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mem2.pNext = out.ext_memory_budget ? &budget_props : nullptr;
    vkGetPhysicalDeviceMemoryProperties2(chosen, &mem2);

    for (uint32_t i = 0; i < mem2.memoryProperties.memoryHeapCount; ++i) {
        VkHeapReport hr;
        hr.index = i;
        hr.flags = mem2.memoryProperties.memoryHeaps[i].flags;
        hr.size_bytes = mem2.memoryProperties.memoryHeaps[i].size;
        if (out.ext_memory_budget) {
            hr.budget_bytes = budget_props.heapBudget[i];
            hr.usage_bytes = budget_props.heapUsage[i];
        }
        out.heaps.push_back(hr);
    }
    for (uint32_t i = 0; i < mem2.memoryProperties.memoryTypeCount; ++i) {
        VkMemTypeReport mt;
        mt.index = i;
        mt.heap_index = mem2.memoryProperties.memoryTypes[i].heapIndex;
        mt.property_flags = mem2.memoryProperties.memoryTypes[i].propertyFlags;
        out.memory_types.push_back(mt);
    }

    // Enumerate Cooperative Matrix modes
    if (out.khr_cooperative_matrix) {
        auto get_cm_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (get_cm_props) {
            uint32_t cm_count = 0;
            if (get_cm_props(chosen, &cm_count, nullptr) == VK_SUCCESS && cm_count > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> cm(cm_count);
                for (auto& c : cm) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (get_cm_props(chosen, &cm_count, cm.data()) == VK_SUCCESS) {
                    for (const auto& c : cm) {
                        VkCoopMatrixMode mode;
                        mode.m = c.MSize;
                        mode.n = c.NSize;
                        mode.k = c.KSize;
                        mode.a_type = fmt_component_type(c.AType);
                        mode.b_type = fmt_component_type(c.BType);
                        mode.c_type = fmt_component_type(c.CType);
                        mode.result_type = fmt_component_type(c.ResultType);
                        mode.saturating_accum = c.saturatingAccumulation != 0;
                        mode.scope = fmt_scope(c.scope);
                        out.coop_modes.push_back(std::move(mode));
                    }
                }
            }
        }
    }

    vkDestroyInstance(instance, nullptr);
    out.success = true;
    return out;
}

std::string format_vk_probe_summary(const VkProbeResult& res) {
    if (!res.success) return "Vulkan Probe FAILED: " + res.error + "\n";

    std::ostringstream oss;
    oss << "Vulkan Device       : " << res.device_name << " (" << res.device_type << ")\n";
    oss << "Vendor / Device ID  : 0x" << std::hex << res.vendor_id << " / 0x" << res.device_id << std::dec << "\n";
    oss << "Vulkan API (Inst/Dev): " << fmt_vk_version(res.instance_api_version)
        << " / " << fmt_vk_version(res.device_api_version) << "\n";
    oss << "Driver              : " << res.driver_name << " | " << res.driver_info
        << " (conformance " << res.conformance_version << ")\n";
    oss << "Subgroup Size       : default=" << res.default_subgroup_size
        << " min=" << res.min_subgroup_size << " max=" << res.max_subgroup_size
        << " (subgroupSizeControl=" << (res.subgroup_size_control ? "true" : "false")
        << ", computeFullSubgroups=" << (res.compute_full_subgroups ? "true" : "false") << ")\n";
    oss << "Compute Capabilities: shaderFloat16=" << (res.shader_float16 ? "true" : "false")
        << " shaderInt8=" << (res.shader_int8 ? "true" : "false")
        << " int8DotAccel(S/U/M)=" << res.int8_dot_signed_accel << "/"
        << res.int8_dot_unsigned_accel << "/" << res.int8_dot_mixed_accel << "\n";
    oss << "Limits              : sharedMem=" << res.max_compute_shared_memory << " B"
        << ", pushConst=" << res.max_push_constants_size << " B"
        << ", maxBuffer=" << fmt_gib(res.max_buffer_size) << "\n";
    oss << "Extensions          : VK_EXT_memory_budget=" << (res.ext_memory_budget ? "true" : "false")
        << ", VK_KHR_cooperative_matrix=" << (res.khr_cooperative_matrix ? "true" : "false")
        << " (feature=" << (res.coop_matrix_feature ? "true" : "false")
        << ", robust=" << (res.coop_matrix_robust_buffer ? "true" : "false") << ")\n";
    oss << "ReBAR (DevLoc+HostVis): " << (res.has_rebar_device_local_host_visible() ? "YES" : "NO") << "\n";

    oss << "Memory Heaps:\n";
    for (const auto& h : res.heaps) {
        oss << "  heap[" << h.index << "] flags=0x" << std::hex << h.flags << std::dec
            << (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT ? " (DEVICE_LOCAL)" : " (HOST)")
            << " size=" << h.size_bytes << " (" << fmt_gib(h.size_bytes) << ")";
        if (res.ext_memory_budget) {
            oss << " budget=" << h.budget_bytes << " (" << fmt_gib(h.budget_bytes) << ")"
                << " usage=" << h.usage_bytes;
        }
        oss << "\n";
    }

    oss << "Cooperative Matrix Modes (" << res.coop_modes.size() << "):\n";
    for (const auto& m : res.coop_modes) {
        oss << "  " << m.m << "x" << m.n << "x" << m.k
            << " A=" << m.a_type << " B=" << m.b_type
            << " C=" << m.c_type << " R=" << m.result_type
            << " scope=" << m.scope
            << (m.saturating_accum ? " sat" : "") << "\n";
    }
    return oss.str();
}

std::string format_vk_probe_markdown(const VkProbeResult& res) {
    if (!res.success) return "Vulkan Probe FAILED: " + res.error + "\n";

    std::ostringstream oss;
    oss << "| Property | Value |\n";
    oss << "| --- | --- |\n";
    oss << "| Device Name | `" << res.device_name << "` (`" << res.device_type << "`) |\n";
    oss << "| Vendor / Device ID | `0x" << std::hex << res.vendor_id << "` / `0x" << res.device_id << std::dec << "` |\n";
    oss << "| Vulkan API Version (Instance / Device) | `" << fmt_vk_version(res.instance_api_version)
        << "` / `" << fmt_vk_version(res.device_api_version) << "` |\n";
    oss << "| Driver | `" << res.driver_name << "` — `" << res.driver_info << "` (conformance `"
        << res.conformance_version << "`) |\n";
    oss << "| Subgroup Size | Default `" << res.default_subgroup_size << "`, min `"
        << res.min_subgroup_size << "` (Wave32), max `" << res.max_subgroup_size << "` (Wave64) |\n";
    oss << "| Subgroup Size Control | `subgroupSizeControl=" << (res.subgroup_size_control ? "true" : "false")
        << "`, `computeFullSubgroups=" << (res.compute_full_subgroups ? "true" : "false") << "` |\n";
    oss << "| 16-bit / 8-bit Arithmetic | `shaderFloat16=" << (res.shader_float16 ? "true" : "false")
        << "`, `shaderInt8=" << (res.shader_int8 ? "true" : "false")
        << "`, `storageBuffer16BitAccess=" << (res.storage_buffer_16bit ? "true" : "false")
        << "`, `storageBuffer8BitAccess=" << (res.storage_buffer_8bit ? "true" : "false") << "` |\n";
    oss << "| Int8 Dot Product Accel | Signed=`" << (res.int8_dot_signed_accel ? "true" : "false")
        << "`, Unsigned=`" << (res.int8_dot_unsigned_accel ? "true" : "false")
        << "`, Mixed=`" << (res.int8_dot_mixed_accel ? "true" : "false") << "` |\n";
    oss << "| Compute Limits | `maxComputeSharedMemorySize=" << res.max_compute_shared_memory
        << " B`, `maxPushConstantsSize=" << res.max_push_constants_size
        << " B`, `maxBufferSize=" << fmt_gib(res.max_buffer_size) << "` |\n";
    oss << "| `VK_EXT_memory_budget` | `" << (res.ext_memory_budget ? "supported" : "missing") << "` |\n";
    oss << "| `VK_KHR_cooperative_matrix` | `" << (res.khr_cooperative_matrix ? "supported" : "missing")
        << "` (`cooperativeMatrix=" << (res.coop_matrix_feature ? "true" : "false")
        << "`, `robust=" << (res.coop_matrix_robust_buffer ? "true" : "false") << "`) |\n";
    oss << "| ReBAR (`DEVICE_LOCAL \\| HOST_VISIBLE`) | `"
        << (res.has_rebar_device_local_host_visible() ? "available" : "unavailable") << "` |\n\n";

    oss << "#### Vulkan Memory Heaps (`VK_EXT_memory_budget`)\n\n";
    oss << "| Heap | Flags | Total Size | Live Budget | Live Usage |\n";
    oss << "| --- | --- | ---: | ---: | ---: |\n";
    for (const auto& h : res.heaps) {
        oss << "| `heap[" << h.index << "]` | `"
            << (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT ? "DEVICE_LOCAL" : "HOST_RAM")
            << "` (`0x" << std::hex << h.flags << std::dec << "`) | "
            << fmt_mib(h.size_bytes) << " (" << h.size_bytes << " B) | "
            << fmt_mib(h.budget_bytes) << " (" << h.budget_bytes << " B) | "
            << fmt_mib(h.usage_bytes) << " |\n";
    }
    oss << "\n";

    if (!res.coop_modes.empty()) {
        oss << "#### `VK_KHR_cooperative_matrix` Supported Modes\n\n";
        oss << "| Shape (`M x N x K`) | A | B | C | Result | Scope | Saturating |\n";
        oss << "| --- | --- | --- | --- | --- | --- | --- |\n";
        for (const auto& m : res.coop_modes) {
            oss << "| `" << m.m << " x " << m.n << " x " << m.k << "` | `"
                << m.a_type << "` | `" << m.b_type << "` | `" << m.c_type << "` | `"
                << m.result_type << "` | `" << m.scope << "` | `"
                << (m.saturating_accum ? "true" : "false") << "` |\n";
        }
    }
    return oss.str();
}

} // namespace qwen4
