#include "qwen4/vk_iq_luts.hpp"
#include "iq_tables.inl"

#include <cstring>
#include <vector>

namespace qwen4 {

IqLutTable upload_iq_luts(VkAllocator& alloc) {
    auto align16 = [](size_t v) -> size_t { return (v + 15u) & ~size_t(15u); };

    const size_t sz_iq1s   = sizeof(iq_tables::iq1s_grid);    // 16,384 B
    const size_t sz_iq2xxs = sizeof(iq_tables::iq2xxs_grid);  //  2,048 B
    const size_t sz_iq2xs  = sizeof(iq_tables::iq2xs_grid);   //  4,096 B
    const size_t sz_iq2s   = sizeof(iq_tables::iq2s_grid);    //  8,192 B
    const size_t sz_iq3xxs = sizeof(iq_tables::iq3xxs_grid);  //  1,024 B
    const size_t sz_iq3s   = sizeof(iq_tables::iq3s_grid);    //  2,048 B
    const size_t sz_signs  = sizeof(iq_tables::ksigns_iq2xs); //    128 B

    const size_t off_iq1s   = 0;
    const size_t off_iq2xxs = align16(off_iq1s + sz_iq1s);
    const size_t off_iq2xs  = align16(off_iq2xxs + sz_iq2xxs);
    const size_t off_iq2s   = align16(off_iq2xs + sz_iq2xs);
    const size_t off_iq3xxs = align16(off_iq2s + sz_iq2s);
    const size_t off_iq3s   = align16(off_iq3xxs + sz_iq3xxs);
    const size_t off_signs  = align16(off_iq3s + sz_iq3s);
    const size_t total_bytes = align16(off_signs + sz_signs);

    std::vector<uint8_t> packed(total_bytes, 0);
    std::memcpy(packed.data() + off_iq1s,   iq_tables::iq1s_grid,    sz_iq1s);
    std::memcpy(packed.data() + off_iq2xxs, iq_tables::iq2xxs_grid,  sz_iq2xxs);
    std::memcpy(packed.data() + off_iq2xs,  iq_tables::iq2xs_grid,   sz_iq2xs);
    std::memcpy(packed.data() + off_iq2s,   iq_tables::iq2s_grid,    sz_iq2s);
    std::memcpy(packed.data() + off_iq3xxs, iq_tables::iq3xxs_grid,  sz_iq3xxs);
    std::memcpy(packed.data() + off_iq3s,   iq_tables::iq3s_grid,    sz_iq3s);
    std::memcpy(packed.data() + off_signs,  iq_tables::ksigns_iq2xs, sz_signs);

    IqLutTable tbl;
    const uint32_t ne[4] = {static_cast<uint32_t>(total_bytes), 1, 1, 1};
    tbl.storage = alloc.alloc(MemoryPoolKind::DeviceLocal, total_bytes, GgmlType::I8, ne);
    alloc.upload_to_device(tbl.storage, packed.data(), total_bytes);

    tbl.iq1s_grid    = tbl.storage.addr + off_iq1s;
    tbl.iq2xxs_grid  = tbl.storage.addr + off_iq2xxs;
    tbl.iq2xs_grid   = tbl.storage.addr + off_iq2xs;
    tbl.iq2s_grid    = tbl.storage.addr + off_iq2s;
    tbl.iq3xxs_grid  = tbl.storage.addr + off_iq3xxs;
    tbl.iq3s_grid    = tbl.storage.addr + off_iq3s;
    tbl.ksigns_iq2xs = tbl.storage.addr + off_signs;
    return tbl;
}

} // namespace qwen4
