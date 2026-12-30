#include "qwen4/vk_ctx.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>

namespace qwen4 {
namespace {

std::vector<uint8_t> read_binary_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("Failed to open SPIR-V file: " + path);
    }
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        throw std::runtime_error("Invalid SPIR-V file size (" + std::to_string(static_cast<long long>(sz)) +
                                 " B) in " + path);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Failed to read SPIR-V file: " + path);
    }
    return buf;
}

void cmd_global_barrier(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 src_stage,
    VkAccessFlags2 src_access,
    VkPipelineStageFlags2 dst_stage,
    VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = src_stage;
    mb.srcAccessMask = src_access;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;

    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace

// --- TimestampQueryPool ---

TimestampQueryPool::TimestampQueryPool(VkDevice device, uint32_t count, float timestamp_period_ns)
    : device_(device), count_(count), timestamp_period_ns_(timestamp_period_ns) {
    if (count == 0) {
        throw std::runtime_error("TimestampQueryPool count must be > 0");
    }
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = count;
    vk_check(vkCreateQueryPool(device_, &qci, nullptr, &pool_), "vkCreateQueryPool");
}

TimestampQueryPool::~TimestampQueryPool() {
    destroy();
}

TimestampQueryPool::TimestampQueryPool(TimestampQueryPool&& other) noexcept
    : device_(other.device_),
      pool_(other.pool_),
      count_(other.count_),
      timestamp_period_ns_(other.timestamp_period_ns_) {
    other.device_ = VK_NULL_HANDLE;
    other.pool_ = VK_NULL_HANDLE;
    other.count_ = 0;
}

TimestampQueryPool& TimestampQueryPool::operator=(TimestampQueryPool&& other) noexcept {
    if (this != &other) {
        destroy();
        device_ = other.device_;
        pool_ = other.pool_;
        count_ = other.count_;
        timestamp_period_ns_ = other.timestamp_period_ns_;
        other.device_ = VK_NULL_HANDLE;
        other.pool_ = VK_NULL_HANDLE;
        other.count_ = 0;
    }
    return *this;
}

void TimestampQueryPool::destroy() {
    if (pool_ != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device_, pool_, nullptr);
    }
    pool_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

void TimestampQueryPool::reset(VkCommandBuffer cmd, uint32_t first, uint32_t count) const {
    vkCmdResetQueryPool(cmd, pool_, first, count);
}

void TimestampQueryPool::write(VkCommandBuffer cmd, VkPipelineStageFlags2 stage, uint32_t query) const {
    vkCmdWriteTimestamp2(cmd, stage, pool_, query);
}

std::vector<uint64_t> TimestampQueryPool::read_ticks(uint32_t first, uint32_t count) const {
    std::vector<uint64_t> ticks(count, 0);
    if (count == 0) return ticks;
    vk_check(
        vkGetQueryPoolResults(
            device_, pool_, first, count,
            ticks.size() * sizeof(uint64_t), ticks.data(), sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
        "vkGetQueryPoolResults");
    return ticks;
}

// --- VkContext ---

VKAPI_ATTR VkBool32 VKAPI_CALL VkContext::debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT types,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* user_data) {
    auto* self = static_cast<VkContext*>(user_data);
    const char* msg = (data && data->pMessage) ? data->pMessage : "";
    const char* id = (data && data->pMessageIdName) ? data->pMessageIdName : "";

    // Ignore missing third-party Windows registry implicit layer JSONs (e.g. SteamOverlay).
    if ((types & VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT) != 0 &&
        (types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) == 0 &&
        std::strstr(msg, "loader_get_json") != nullptr) {
        return VK_FALSE;
    }

    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        if (self) self->validation_errors_.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[VK ERROR][%s] %s\n", id, msg);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        if (self) self->validation_warnings_.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[VK WARN][%s]  %s\n", id, msg);
    }
    return VK_FALSE;
}

VkContext::VkContext(const VkContextConfig& cfg) {
    try {
        std::vector<const char*> layers;
        std::vector<const char*> instance_exts;

        if (cfg.enable_validation) {
            uint32_t layer_count = 0;
            vk_check(vkEnumerateInstanceLayerProperties(&layer_count, nullptr),
                     "vkEnumerateInstanceLayerProperties(count)");
            std::vector<VkLayerProperties> avail_layers(layer_count);
            vk_check(vkEnumerateInstanceLayerProperties(&layer_count, avail_layers.data()),
                     "vkEnumerateInstanceLayerProperties");

            bool has_val = false;
            for (const auto& l : avail_layers) {
                if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                    has_val = true;
                    break;
                }
            }
            if (!has_val) {
                throw std::runtime_error("VK_LAYER_KHRONOS_validation requested but not installed");
            }
            layers.push_back("VK_LAYER_KHRONOS_validation");

            uint32_t ext_count = 0;
            vk_check(vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr),
                     "vkEnumerateInstanceExtensionProperties(count)");
            std::vector<VkExtensionProperties> avail_exts(ext_count);
            vk_check(vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, avail_exts.data()),
                     "vkEnumerateInstanceExtensionProperties");
            bool has_dbg = false;
            for (const auto& e : avail_exts) {
                if (std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0) {
                    has_dbg = true;
                    break;
                }
            }
            if (!has_dbg) {
                throw std::runtime_error("VK_EXT_debug_utils missing with validation enabled");
            }
            instance_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            validation_active_ = true;
        }

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "qwen4-vk";
        app.applicationVersion = VK_MAKE_VERSION(0, 3, 0);
        app.pEngineName = "qwen4-vk";
        app.engineVersion = VK_MAKE_VERSION(0, 3, 0);
        app.apiVersion = VK_API_VERSION_1_3;

        VkDebugUtilsMessengerCreateInfoEXT dbg_ci{};
        dbg_ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        dbg_ci.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dbg_ci.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dbg_ci.pfnUserCallback = &VkContext::debug_callback;
        dbg_ci.pUserData = this;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        ici.enabledLayerCount = static_cast<uint32_t>(layers.size());
        ici.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
        ici.enabledExtensionCount = static_cast<uint32_t>(instance_exts.size());
        ici.ppEnabledExtensionNames = instance_exts.empty() ? nullptr : instance_exts.data();
        if (validation_active_) {
            ici.pNext = &dbg_ci;
        }

        vk_check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance(1.3)");

        if (validation_active_) {
            auto create_dbg = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
            if (!create_dbg) {
                throw std::runtime_error("vkGetInstanceProcAddr(vkCreateDebugUtilsMessengerEXT) returned null");
            }
            vk_check(create_dbg(instance_, &dbg_ci, nullptr, &debug_messenger_),
                     "vkCreateDebugUtilsMessengerEXT");
        }

        uint32_t dev_count = 0;
        vk_check(vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr),
                 "vkEnumeratePhysicalDevices(count)");
        if (dev_count == 0) {
            throw std::runtime_error("No Vulkan physical devices found");
        }
        std::vector<VkPhysicalDevice> devices(dev_count);
        vk_check(vkEnumeratePhysicalDevices(instance_, &dev_count, devices.data()),
                 "vkEnumeratePhysicalDevices");

        physical_device_ = devices[0];
        for (VkPhysicalDevice d : devices) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                p.apiVersion >= VK_API_VERSION_1_3) {
                physical_device_ = d;
                break;
            }
        }

        VkPhysicalDeviceExternalMemoryHostPropertiesEXT ext_host_props{};
        ext_host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;

        VkPhysicalDeviceVulkan13Properties vk13_props{};
        vk13_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        vk13_props.pNext = &ext_host_props;

        VkPhysicalDeviceVulkan12Properties vk12_props{};
        vk12_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
        vk12_props.pNext = &vk13_props;

        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        sg_props.pNext = &vk12_props;

        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &sg_props;
        vkGetPhysicalDeviceProperties2(physical_device_, &props2);

        if (props2.properties.apiVersion < VK_API_VERSION_1_3) {
            throw std::runtime_error("Selected GPU does not support Vulkan 1.3");
        }
        if (vk13_props.minSubgroupSize > 32 || vk13_props.maxSubgroupSize < 32 ||
            (vk13_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0) {
            throw std::runtime_error("GPU does not support requiredSubgroupSize=32 on compute stage");
        }

        device_name_ = props2.properties.deviceName;
        driver_info_ = std::string(vk12_props.driverName) + " " + vk12_props.driverInfo;
        device_api_version_ = props2.properties.apiVersion;
        timestamp_period_ns_ = props2.properties.limits.timestampPeriod;
        max_push_constants_size_ = props2.properties.limits.maxPushConstantsSize;
        max_buffer_size_ = vk13_props.maxBufferSize;

        uint32_t dev_ext_count = 0;
        vk_check(vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &dev_ext_count, nullptr),
                 "vkEnumerateDeviceExtensionProperties(count)");
        std::vector<VkExtensionProperties> dev_exts(dev_ext_count);
        vk_check(vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &dev_ext_count, dev_exts.data()),
                 "vkEnumerateDeviceExtensionProperties");

        bool has_mem_budget = false;
        bool has_cm_ext = false;
        bool has_ext_host = false;
        bool has_pep_ext = false;
        for (const auto& e : dev_exts) {
            if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
                has_mem_budget = true;
            }
            if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
                has_cm_ext = true;
            }
            if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                has_ext_host = true;
            }
            if (std::strcmp(e.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0) {
                has_pep_ext = true;
            }
        }
        if (!has_mem_budget) {
            throw std::runtime_error("Required device extension VK_EXT_memory_budget not available");
        }

        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR avail_pep{};
        avail_pep.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR avail_cm{};
        avail_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        avail_cm.pNext = has_pep_ext ? &avail_pep : nullptr;

        VkPhysicalDeviceVulkan13Features avail13{};
        avail13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        avail13.pNext = has_cm_ext ? &avail_cm : (has_pep_ext ? static_cast<void*>(&avail_pep) : nullptr);

        VkPhysicalDeviceVulkan12Features avail12{};
        avail12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        avail12.pNext = &avail13;

        VkPhysicalDeviceVulkan11Features avail11{};
        avail11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        avail11.pNext = &avail12;

        VkPhysicalDeviceFeatures2 avail2{};
        avail2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        avail2.pNext = &avail11;
        vkGetPhysicalDeviceFeatures2(physical_device_, &avail2);

        auto require_feat = [](VkBool32 v, const char* name) {
            if (v != VK_TRUE) {
                throw std::runtime_error(std::string("Missing required Vulkan feature: ") + name);
            }
        };
        require_feat(avail2.features.shaderInt64, "shaderInt64");
        require_feat(avail2.features.shaderInt16, "shaderInt16");
        require_feat(avail11.storageBuffer16BitAccess, "storageBuffer16BitAccess");
        require_feat(avail11.uniformAndStorageBuffer16BitAccess, "uniformAndStorageBuffer16BitAccess");
        require_feat(avail12.bufferDeviceAddress, "bufferDeviceAddress");
        require_feat(avail12.shaderFloat16, "shaderFloat16");
        require_feat(avail12.shaderInt8, "shaderInt8");
        require_feat(avail12.storageBuffer8BitAccess, "storageBuffer8BitAccess");
        require_feat(avail12.uniformAndStorageBuffer8BitAccess, "uniformAndStorageBuffer8BitAccess");
        require_feat(avail12.scalarBlockLayout, "scalarBlockLayout");
        require_feat(avail12.timelineSemaphore, "timelineSemaphore");
        require_feat(avail12.shaderSubgroupExtendedTypes, "shaderSubgroupExtendedTypes");
        require_feat(avail13.subgroupSizeControl, "subgroupSizeControl");
        require_feat(avail13.computeFullSubgroups, "computeFullSubgroups");
        require_feat(avail13.synchronization2, "synchronization2");
        require_feat(avail13.shaderIntegerDotProduct, "shaderIntegerDotProduct");
        require_feat(avail13.maintenance4, "maintenance4");

        const bool use_coop_matrix =
            has_cm_ext &&
            avail_cm.cooperativeMatrix == VK_TRUE &&
            avail12.vulkanMemoryModel == VK_TRUE &&
            avail12.vulkanMemoryModelDeviceScope == VK_TRUE;
        has_coop_matrix_ = use_coop_matrix;

        const bool use_pep = has_pep_ext && (avail_pep.pipelineExecutableInfo == VK_TRUE);
        has_pipeline_exec_props_ = use_pep;

        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR en_pep{};
        en_pep.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        en_pep.pipelineExecutableInfo = VK_TRUE;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm{};
        en_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        en_cm.cooperativeMatrix = VK_TRUE;
        en_cm.pNext = use_pep ? &en_pep : nullptr;

        VkPhysicalDeviceVulkan13Features en13{};
        en13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        en13.pNext = use_coop_matrix ? static_cast<void*>(&en_cm) : (use_pep ? static_cast<void*>(&en_pep) : nullptr);
        en13.subgroupSizeControl = VK_TRUE;
        en13.computeFullSubgroups = VK_TRUE;
        en13.synchronization2 = VK_TRUE;
        en13.shaderIntegerDotProduct = VK_TRUE;
        en13.maintenance4 = VK_TRUE;

        VkPhysicalDeviceVulkan12Features en12{};
        en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        en12.pNext = &en13;
        en12.bufferDeviceAddress = VK_TRUE;
        en12.shaderFloat16 = VK_TRUE;
        en12.shaderInt8 = VK_TRUE;
        en12.storageBuffer8BitAccess = VK_TRUE;
        en12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
        en12.scalarBlockLayout = VK_TRUE;
        en12.timelineSemaphore = VK_TRUE;
        en12.shaderSubgroupExtendedTypes = VK_TRUE;
        if (use_coop_matrix) {
            en12.vulkanMemoryModel = VK_TRUE;
            en12.vulkanMemoryModelDeviceScope = VK_TRUE;
        }

        VkPhysicalDeviceVulkan11Features en11{};
        en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        en11.pNext = &en12;
        en11.storageBuffer16BitAccess = VK_TRUE;
        en11.uniformAndStorageBuffer16BitAccess = VK_TRUE;

        VkPhysicalDeviceFeatures2 en2{};
        en2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        en2.pNext = &en11;
        en2.features.shaderInt64 = VK_TRUE;
        en2.features.shaderInt16 = VK_TRUE;

        // Queue family selection: compute + dedicated SDMA transfer
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, qfs.data());

        int chosen_qf = -1;
        auto is_good_compute_qf = [](const VkQueueFamilyProperties& q) {
            return q.queueCount > 0 &&
                   (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 &&
                   (q.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 &&
                   q.timestampValidBits >= 32;
        };

        if (cfg.prefer_dedicated_compute) {
            for (uint32_t i = 0; i < qf_count; ++i) {
                if (is_good_compute_qf(qfs[i]) && (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                    chosen_qf = static_cast<int>(i);
                    break;
                }
            }
        }
        if (chosen_qf < 0) {
            for (uint32_t i = 0; i < qf_count; ++i) {
                if (is_good_compute_qf(qfs[i])) {
                    chosen_qf = static_cast<int>(i);
                    break;
                }
            }
        }
        if (chosen_qf < 0) {
            throw std::runtime_error("No compute+transfer queue family with valid timestamps found");
        }

        compute_queue_family_ = static_cast<uint32_t>(chosen_qf);
        compute_queue_flags_ = qfs[compute_queue_family_].queueFlags;
        timestamp_valid_bits_ = qfs[compute_queue_family_].timestampValidBits;

        int xfer_qf = -1;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (i == compute_queue_family_) continue;
            if (qfs[i].queueCount > 0 &&
                (qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 &&
                (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0 &&
                (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                xfer_qf = static_cast<int>(i);
                break;
            }
        }
        if (xfer_qf >= 0) {
            has_dedicated_transfer_ = true;
            transfer_queue_family_ = static_cast<uint32_t>(xfer_qf);
        } else {
            has_dedicated_transfer_ = false;
            transfer_queue_family_ = compute_queue_family_;
        }

        const float queue_prio = 1.0f;
        std::vector<VkDeviceQueueCreateInfo> queue_cis;
        {
            VkDeviceQueueCreateInfo qci{};
            qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci.queueFamilyIndex = compute_queue_family_;
            qci.queueCount = 1;
            qci.pQueuePriorities = &queue_prio;
            queue_cis.push_back(qci);
        }
        if (has_dedicated_transfer_) {
            VkDeviceQueueCreateInfo tci{};
            tci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            tci.queueFamilyIndex = transfer_queue_family_;
            tci.queueCount = 1;
            tci.pQueuePriorities = &queue_prio;
            queue_cis.push_back(tci);
        }

        std::vector<const char*> enabled_dev_exts = {VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
        if (use_coop_matrix) {
            enabled_dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }
        has_ext_mem_host_ = has_ext_host;
        min_host_ptr_align_ = ext_host_props.minImportedHostPointerAlignment
                                  ? ext_host_props.minImportedHostPointerAlignment
                                  : 4096ull;
        if (has_ext_host) {
            enabled_dev_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        }
        if (use_pep) {
            enabled_dev_exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        }
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &en2;
        dci.queueCreateInfoCount = static_cast<uint32_t>(queue_cis.size());
        dci.pQueueCreateInfos = queue_cis.data();
        dci.enabledExtensionCount = static_cast<uint32_t>(enabled_dev_exts.size());
        dci.ppEnabledExtensionNames = enabled_dev_exts.data();

        vk_check(vkCreateDevice(physical_device_, &dci, nullptr, &device_), "vkCreateDevice");
        vkGetDeviceQueue(device_, compute_queue_family_, 0, &compute_queue_);
        vkGetDeviceQueue(device_, transfer_queue_family_, 0, &transfer_queue_);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = compute_queue_family_;
        vk_check(vkCreateCommandPool(device_, &cpci, nullptr, &command_pool_), "vkCreateCommandPool");

        if (has_dedicated_transfer_) {
            VkCommandPoolCreateInfo tcpci{};
            tcpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            tcpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            tcpci.queueFamilyIndex = transfer_queue_family_;
            vk_check(vkCreateCommandPool(device_, &tcpci, nullptr, &transfer_command_pool_),
                     "vkCreateCommandPool(transfer)");
        } else {
            transfer_command_pool_ = command_pool_;
        }

        auto create_timeline = [&]() -> VkSemaphore {
            VkSemaphoreTypeCreateInfo stci{};
            stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            stci.initialValue = 0;

            VkSemaphoreCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            sci.pNext = &stci;
            VkSemaphore sem = VK_NULL_HANDLE;
            vk_check(vkCreateSemaphore(device_, &sci, nullptr, &sem), "vkCreateSemaphore(timeline)");
            return sem;
        };

        timeline_sem_ = create_timeline();
        transfer_timeline_sem_ = create_timeline();
    } catch (...) {
        cleanup();
        throw;
    }
}

VkContext::~VkContext() {
    cleanup();
}

void VkContext::cleanup() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        if (transfer_timeline_sem_ != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, transfer_timeline_sem_, nullptr);
            transfer_timeline_sem_ = VK_NULL_HANDLE;
        }
        if (timeline_sem_ != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, timeline_sem_, nullptr);
            timeline_sem_ = VK_NULL_HANDLE;
        }
        if (has_dedicated_transfer_ && transfer_command_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, transfer_command_pool_, nullptr);
            transfer_command_pool_ = VK_NULL_HANDLE;
        }
        if (command_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, command_pool_, nullptr);
            command_pool_ = VK_NULL_HANDLE;
        }
        transfer_command_pool_ = VK_NULL_HANDLE;
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (debug_messenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        auto destroy_dbg = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroy_dbg) {
            destroy_dbg(instance_, debug_messenger_, nullptr);
        }
        debug_messenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

TimestampQueryPool VkContext::create_timestamp_pool(uint32_t count) const {
    return TimestampQueryPool(device_, count, timestamp_period_ns_);
}

ComputePipeline VkContext::create_compute_pipeline(
    const std::string& spv_path,
    uint32_t push_constant_size,
    const VkSpecializationInfo* spec_info,
    bool capture_stats) const {
    if (push_constant_size == 0 || push_constant_size > max_push_constants_size_) {
        throw std::runtime_error("Invalid push_constant_size: " + std::to_string(push_constant_size));
    }

    const auto spv = read_binary_file(spv_path);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(spv.data());

    VkShaderModule shader = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(device_, &smci, nullptr, &shader), "vkCreateShaderModule");

    ComputePipeline out;
    out.push_constant_size = push_constant_size;

    try {
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = push_constant_size;

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 0;
        plci.pSetLayouts = nullptr;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        vk_check(vkCreatePipelineLayout(device_, &plci, nullptr, &out.layout), "vkCreatePipelineLayout");

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_req{};
        sg_req.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        sg_req.requiredSubgroupSize = 32;

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.pNext = &sg_req;
        stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = shader;
        stage.pName = "main";
        stage.pSpecializationInfo = spec_info;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.flags = (capture_stats && has_pipeline_exec_props_)
                         ? VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR
                         : 0u;
        cpci.stage = stage;
        cpci.layout = out.layout;

        vk_check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &out.pipeline),
                 "vkCreateComputePipelines");
    } catch (...) {
        if (out.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, out.pipeline, nullptr);
        if (out.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, out.layout, nullptr);
        vkDestroyShaderModule(device_, shader, nullptr);
        throw;
    }

    vkDestroyShaderModule(device_, shader, nullptr);
    return out;
}

PipelineExecStats VkContext::query_pipeline_stats(VkPipeline pipeline) const {
    PipelineExecStats res;
    if (!has_pipeline_exec_props_ || pipeline == VK_NULL_HANDLE) return res;
    auto fn_exec = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
    auto fn_stat = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
    if (!fn_exec || !fn_stat) return res;

    VkPipelineInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    pi.pipeline = pipeline;
    uint32_t ec = 0;
    if (fn_exec(device_, &pi, &ec, nullptr) != VK_SUCCESS || ec == 0) return res;
    std::vector<VkPipelineExecutablePropertiesKHR> eps(ec);
    for (auto& e : eps) e.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    if (fn_exec(device_, &pi, &ec, eps.data()) != VK_SUCCESS) return res;

    VkPipelineExecutableInfoKHR ei{};
    ei.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
    ei.pipeline = pipeline;
    ei.executableIndex = 0;
    uint32_t sc = 0;
    if (fn_stat(device_, &ei, &sc, nullptr) != VK_SUCCESS || sc == 0) return res;
    std::vector<VkPipelineExecutableStatisticKHR> stats(sc);
    for (auto& s : stats) s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
    if (fn_stat(device_, &ei, &sc, stats.data()) != VK_SUCCESS) return res;

    res.valid = true;
    bool got_vgpr = false, got_sgpr = false, got_lds = false, got_scratch = false;
    for (const auto& s : stats) {
        uint64_t num = 0;
        if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) {
            if (s.value.i64 < 0) continue;
            num = static_cast<uint64_t>(s.value.i64);
        } else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) {
            num = s.value.u64;
        } else {
            continue;
        }
        std::string low = s.name;
        for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if ((low.find("vgpr") != std::string::npos || low.find("vector register") != std::string::npos) && !got_vgpr) {
            res.vgprs = num; got_vgpr = true;
        } else if ((low.find("sgpr") != std::string::npos || low.find("scalar register") != std::string::npos) && !got_sgpr) {
            res.sgprs = num; got_sgpr = true;
        } else if (low == "ldsusagesizeinbytes") {
            res.lds_bytes = num; got_lds = true;
        } else if ((low.find("lds") != std::string::npos || low.find("shared") != std::string::npos) && !got_lds) {
            res.lds_bytes = num; got_lds = true;
        } else if (low.find("scratch") != std::string::npos && !got_scratch) {
            res.scratch_bytes = num; got_scratch = true;
        }
    }
    return res;
}

bool VkContext::import_host_buffer(
    const void* host_ptr,
    uint64_t size_bytes,
    VkBuffer& out_buf,
    VkDeviceMemory& out_mem,
    VkDeviceAddress& out_addr) const {
    out_buf = VK_NULL_HANDLE;
    out_mem = VK_NULL_HANDLE;
    out_addr = 0;
    if (!has_ext_mem_host_ || host_ptr == nullptr || size_bytes == 0) return false;

    auto get_props = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(device_, "vkGetMemoryHostPointerPropertiesEXT"));
    if (!get_props) return false;

    VkMemoryHostPointerPropertiesEXT hp_props{};
    hp_props.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    if (get_props(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr, &hp_props) != VK_SUCCESS) {
        return false;
    }

    VkExternalMemoryBufferCreateInfo ext_bci{};
    ext_bci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    uint32_t qfs[2] = {compute_queue_family_, transfer_queue_family_};
    const bool concurrent = has_dedicated_transfer_ && (qfs[0] != qfs[1]);

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &ext_bci;
    bci.size = size_bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
    bci.queueFamilyIndexCount = concurrent ? 2u : 0u;
    bci.pQueueFamilyIndices = concurrent ? qfs : nullptr;

    if (vkCreateBuffer(device_, &bci, nullptr, &out_buf) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out_buf, &req);
    const uint32_t valid_bits = req.memoryTypeBits & hp_props.memoryTypeBits;
    if (valid_bits == 0) {
        vkDestroyBuffer(device_, out_buf, nullptr);
        out_buf = VK_NULL_HANDLE;
        return false;
    }

    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mp);
    uint32_t chosen_type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((valid_bits & (1u << i)) == 0) continue;
        if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
            chosen_type = i;
            if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) break;
        }
    }
    if (chosen_type == UINT32_MAX) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((valid_bits & (1u << i)) != 0) { chosen_type = i; break; }
        }
    }
    if (chosen_type == UINT32_MAX) {
        vkDestroyBuffer(device_, out_buf, nullptr);
        out_buf = VK_NULL_HANDLE;
        return false;
    }

    VkImportMemoryHostPointerInfoEXT imp{};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = const_cast<void*>(host_ptr);

    VkMemoryAllocateFlagsInfo afi{};
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.pNext = &imp;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &afi;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = chosen_type;

    if (vkAllocateMemory(device_, &mai, nullptr, &out_mem) != VK_SUCCESS) {
        vkDestroyBuffer(device_, out_buf, nullptr);
        out_buf = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(device_, out_buf, out_mem, 0) != VK_SUCCESS) {
        vkFreeMemory(device_, out_mem, nullptr);
        vkDestroyBuffer(device_, out_buf, nullptr);
        out_buf = VK_NULL_HANDLE;
        out_mem = VK_NULL_HANDLE;
        return false;
    }

    VkBufferDeviceAddressInfo bdai{};
    bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = out_buf;
    out_addr = vkGetBufferDeviceAddress(device_, &bdai);
    return out_addr != 0;
}

void VkContext::destroy_pipeline(ComputePipeline& p) const {
    if (device_ == VK_NULL_HANDLE) return;
    if (p.pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device_, p.pipeline, nullptr);
        p.pipeline = VK_NULL_HANDLE;
    }
    if (p.layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device_, p.layout, nullptr);
        p.layout = VK_NULL_HANDLE;
    }
    p.push_constant_size = 0;
}

VkCommandBuffer VkContext::allocate_cmd_buffer() const {
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = command_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(device_, &cbai, &cmd), "vkAllocateCommandBuffers");
    return cmd;
}

void VkContext::free_cmd_buffer(VkCommandBuffer cmd) const {
    if (cmd != VK_NULL_HANDLE && command_pool_ != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    }
}

VkCommandBuffer VkContext::allocate_transfer_cmd_buffer() const {
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = transfer_command_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(device_, &cbai, &cmd), "vkAllocateCommandBuffers(transfer)");
    return cmd;
}

void VkContext::free_transfer_cmd_buffer(VkCommandBuffer cmd) const {
    if (cmd != VK_NULL_HANDLE && transfer_command_pool_ != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(device_, transfer_command_pool_, 1, &cmd);
    }
}

uint64_t VkContext::submit_compute_async(
    VkCommandBuffer cmd,
    VkSemaphore extra_wait_sem,
    uint64_t extra_wait_val,
    VkPipelineStageFlags2 wait_stage) {
    const uint64_t signal_val = ++timeline_value_;

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd;

    VkSemaphoreSubmitInfo wait_si{};
    wait_si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    wait_si.semaphore = extra_wait_sem;
    wait_si.value = extra_wait_val;
    wait_si.stageMask = wait_stage;

    VkSemaphoreSubmitInfo sig_si{};
    sig_si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    sig_si.semaphore = timeline_sem_;
    sig_si.value = signal_val;
    sig_si.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkSubmitInfo2 si2{};
    si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si2.waitSemaphoreInfoCount = (extra_wait_sem != VK_NULL_HANDLE && extra_wait_val > 0) ? 1u : 0u;
    si2.pWaitSemaphoreInfos = (si2.waitSemaphoreInfoCount > 0) ? &wait_si : nullptr;
    si2.commandBufferInfoCount = 1;
    si2.pCommandBufferInfos = &cbsi;
    si2.signalSemaphoreInfoCount = 1;
    si2.pSignalSemaphoreInfos = &sig_si;

    vk_check(vkQueueSubmit2(compute_queue_, 1, &si2, VK_NULL_HANDLE), "vkQueueSubmit2(compute)");
    return signal_val;
}

void VkContext::wait_compute(uint64_t value) const {
    if (value == 0) return;
    VkSemaphoreWaitInfo swi{};
    swi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    swi.semaphoreCount = 1;
    swi.pSemaphores = &timeline_sem_;
    swi.pValues = &value;
    vk_check(vkWaitSemaphores(device_, &swi, UINT64_MAX), "vkWaitSemaphores(compute)");
}

uint64_t VkContext::submit_transfer_async(VkCommandBuffer cmd) {
    const uint64_t signal_val = ++transfer_timeline_value_;

    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cmd;

    VkSemaphoreSubmitInfo sig_si{};
    sig_si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    sig_si.semaphore = transfer_timeline_sem_;
    sig_si.value = signal_val;
    sig_si.stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;

    VkSubmitInfo2 si2{};
    si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si2.commandBufferInfoCount = 1;
    si2.pCommandBufferInfos = &cbsi;
    si2.signalSemaphoreInfoCount = 1;
    si2.pSignalSemaphoreInfos = &sig_si;

    vk_check(vkQueueSubmit2(transfer_queue_, 1, &si2, VK_NULL_HANDLE), "vkQueueSubmit2(transfer)");
    return signal_val;
}

void VkContext::wait_transfer(uint64_t value) const {
    if (value == 0) return;
    VkSemaphoreWaitInfo swi{};
    swi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    swi.semaphoreCount = 1;
    swi.pSemaphores = &transfer_timeline_sem_;
    swi.pValues = &value;
    vk_check(vkWaitSemaphores(device_, &swi, UINT64_MAX), "vkWaitSemaphores(transfer)");
}

uint64_t VkContext::transfer_completed_val() const {
    if (transfer_timeline_sem_ == VK_NULL_HANDLE) return 0;
    uint64_t val = 0;
    vk_check(vkGetSemaphoreCounterValue(device_, transfer_timeline_sem_, &val),
             "vkGetSemaphoreCounterValue(transfer)");
    return val;
}

void VkContext::submit_and_wait(VkCommandBuffer cmd) {
    const uint64_t val = submit_compute_async(cmd);
    wait_compute(val);
}

void VkContext::cmd_barrier_transfer_to_compute(VkCommandBuffer cmd) {
    cmd_global_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void VkContext::cmd_barrier_transfer_to_host(VkCommandBuffer cmd) {
    cmd_global_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_HOST_READ_BIT);
}

void VkContext::cmd_barrier_compute_to_compute(VkCommandBuffer cmd) {
    cmd_global_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void VkContext::cmd_barrier_compute_to_host(VkCommandBuffer cmd) {
    cmd_global_barrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_HOST_READ_BIT);
}

} // namespace qwen4
