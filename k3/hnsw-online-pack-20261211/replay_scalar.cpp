#include <cstddef>
#include <cstdint>
extern "C" void scalar_scores(const int8_t* query, const int8_t* base, int32_t* scores,
                              size_t m, size_t n, size_t d, size_t stride) {
    for (size_t i = 0; i < m; ++i) for (size_t j = 0; j < n; ++j) {
        const int8_t* q = query + i * stride;
        const int8_t* b = base + j * stride;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        size_t k = 0;
        for (; k + 4 <= d; k += 4) {
            s0 += int32_t(q[k]) * b[k];
            s1 += int32_t(q[k+1]) * b[k+1];
            s2 += int32_t(q[k+2]) * b[k+2];
            s3 += int32_t(q[k+3]) * b[k+3];
        }
        for (; k < d; ++k) s0 += int32_t(q[k]) * b[k];
        scores[i*n+j] = (s0+s1)+(s2+s3);
    }
}
