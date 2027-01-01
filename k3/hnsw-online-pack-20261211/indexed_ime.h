#pragma once

extern "C" void ime_indexed_1x8(const int8_t*, const int8_t*, size_t, const uint32_t*, int32_t*);
extern "C" void ime_indexed_1x16(const int8_t*, const int8_t*, size_t, const uint32_t*, int32_t*);
extern "C" void ime_indexed_1x24(const int8_t*, const int8_t*, size_t, const uint32_t*, int32_t*);
extern "C" void ime_indexed_1x32(const int8_t*, const int8_t*, size_t, const uint32_t*, int32_t*);

extern "C" void ime_rowload_1x8(const int8_t*, const int8_t*, size_t, const int8_t* const*, int32_t*);
extern "C" void ime_rowload_1x16(const int8_t*, const int8_t*, size_t, const int8_t* const*, int32_t*);
extern "C" void ime_rowload_1x24(const int8_t*, const int8_t*, size_t, const int8_t* const*, int32_t*);
extern "C" void ime_rowload_1x32(const int8_t*, const int8_t*, size_t, const int8_t* const*, int32_t*);

namespace {
void score_indexed(size_t width, const int8_t* query, const Vectors& base,
                   const uint32_t* ids, int32_t* scores) {
    switch (width) {
        case 8: ime_indexed_1x8(query, base.codes.data(), base.dimension, ids, scores); break;
        case 16: ime_indexed_1x16(query, base.codes.data(), base.dimension, ids, scores); break;
        case 24: ime_indexed_1x24(query, base.codes.data(), base.dimension, ids, scores); break;
        case 32: ime_indexed_1x32(query, base.codes.data(), base.dimension, ids, scores); break;
    }
}

void score_rowload(size_t width, const int8_t* query, const Vectors& base,
                   const int8_t* const* rows, int32_t* scores) {
    switch (width) {
        case 8: ime_rowload_1x8(query, base.codes.data(), base.dimension, rows, scores); break;
        case 16: ime_rowload_1x16(query, base.codes.data(), base.dimension, rows, scores); break;
        case 24: ime_rowload_1x24(query, base.codes.data(), base.dimension, rows, scores); break;
        case 32: ime_rowload_1x32(query, base.codes.data(), base.dimension, rows, scores); break;
    }
}
}
