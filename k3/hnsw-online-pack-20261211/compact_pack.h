#pragma once

extern "C" void ime_int8_ip_1x8_k(const int8_t*, const int8_t*, size_t, int32_t*);
extern "C" void ime_int8_ip_1x16_k(const int8_t*, const int8_t*, size_t, int32_t*);
extern "C" void ime_int8_ip_1x24_k(const int8_t*, const int8_t*, size_t, int32_t*);

namespace {
template<size_t Columns>
void pack_compact(size_t count, size_t dimension, int8_t* tile, const int8_t* const* rows) {
    // Zero padding is at most seven rows. Each K32 slice has its own stride.
    const size_t padding = (Columns - count) * kTileWidth;
    if (padding != 0) {
        const size_t vl = __riscv_vsetvl_e8m2(padding);
        const auto zero = __riscv_vmv_v_x_i8m2(0, vl);
        for (size_t k = 0; k < dimension; k += kTileWidth) {
            __riscv_vse8_v_i8m2(tile + k * Columns + count * kTileWidth, zero, vl);
        }
    }
    for (size_t n = 0; n < count; ++n) {
        auto* destination = tile + n * kTileWidth;
        const auto row = __riscv_vle8_v_i8m1(rows[n], dimension);
        __riscv_vse8_v_i8m1(destination, row, kTileWidth);
        for (size_t k = kTileWidth; k < dimension; k += kTileWidth) {
            const auto fragment = __riscv_vslidedown_vx_i8m1(row, k, kTileWidth);
            __riscv_vse8_v_i8m1(destination + k * Columns, fragment, kTileWidth);
        }
    }
}

void pack_by_width(size_t width, size_t count, size_t dimension, int8_t* packed,
                   const int8_t* const* rows) {
    switch (width) {
        case 8: pack_compact<8>(count, dimension, packed, rows); break;
        case 16: pack_compact<16>(count, dimension, packed, rows); break;
        case 24: pack_compact<24>(count, dimension, packed, rows); break;
        case 32: pack_compact<32>(count, dimension, packed, rows); break;
    }
}

void score_by_width(size_t width, const int8_t* query, const int8_t* packed,
                    size_t blocks, int32_t* dots) {
    switch (width) {
        case 8: ime_int8_ip_1x8_k(query, packed, blocks, dots); break;
        case 16: ime_int8_ip_1x16_k(query, packed, blocks, dots); break;
        case 24: ime_int8_ip_1x24_k(query, packed, blocks, dots); break;
        case 32: knowhere_ime_int8_ip_1x32_k(query, packed, blocks, dots); break;
    }
}
}
