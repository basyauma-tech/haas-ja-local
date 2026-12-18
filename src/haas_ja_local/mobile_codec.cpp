// Independent byte rANS streams per matrix. The decoder requires no ML framework.
#include "mobile_codec.h"
#include <algorithm>
#include <memory>
#include <numeric>
#include <cstdint>
#include <cstring>

static constexpr uint32_t low = 1u << 23;
static constexpr int bits = 14;
static constexpr uint32_t total = 1u << bits;

extern "C" int haas_expand_freq(const uint16_t *input, int groups, int width, uint16_t *output) {
    if (!input || !output || width < 2 || width > 256 || width % 2) return -1;
    if (groups != 8 && groups != 16) return -1;
    const int k = width / 2;
    for (int g = 0; g < groups; ++g) {
        const uint16_t *src = input + g * width;
        uint16_t *dst = output + g * 256;
        std::copy_n(src, k, dst);
        std::fill(dst + k, dst + 256 - k, 0);
        std::copy_n(src + k, k, dst + 256 - k);
    }
    return 0;
}

// Frequencies are stored in the model (uint16 little endian, 256 entries).
extern "C" int pack_codes(const uint8_t *in, int count, const uint16_t *freq,
                          uint8_t *out, int capacity) {
    uint32_t start[256], sum = 0;
    for (int i=0; i<256; ++i) { start[i] = sum; sum += freq[i]; }
    if (sum != total || capacity < 4) return -1;
    uint32_t x = low;
    int p = capacity;
    for (int i=count-1; i>=0; --i) {
        unsigned s = in[i], f = freq[s];
        if (!f) return -1;
        while (x >= ((low >> bits) << 8) * f) {
            if (p <= 4) return -1;
            out[--p] = uint8_t(x);
            x >>= 8;
        }
        x = ((x / f) << bits) + x % f + start[s];
    }
    for (int i=3; i>=0; --i) out[--p] = uint8_t(x >> (8*i));
    return p;
}

extern "C" int unpack_codes(const uint8_t *in, int bytes, const uint16_t *freq,
                            uint8_t *out, int count) {
    if (bytes < 4 || count < 0) return -1;
    uint8_t table[total];
    uint32_t start[256], sum = 0;
    for (int i=0; i<256; ++i) {
        start[i] = sum;
        if (sum + freq[i] > total) return -1;
        std::memset(table + sum, i, freq[i]);
        sum += freq[i];
    }
    if (sum != total) return -1;
    uint32_t x = 0;
    for (int i=0; i<4; ++i) x |= uint32_t(in[i]) << (8*i);
    if (x < low || x >= (low << 8)) return -1;
    int p = 4;
    for (int i=0; i<count; ++i) {
        unsigned v = x & (total - 1);
        unsigned s = table[v];
        out[i] = uint8_t(s);
        x = freq[s] * (x >> bits) + v - start[s];
        while (x < low) {
            if (p >= bytes) return -1;
            x = (x << 8) | in[p++];
        }
    }
    return (p == bytes && x == low) ? 0 : -1;
}

static int unpack_matrix(const uint8_t *data, int bytes, const uint16_t *freq,
                         const int32_t *lengths, const uint16_t *col, int groups,
                         int rows, int cols, int8_t *output, const uint8_t *bins) {
    if (!data || !freq || !output || bytes < 4 || rows <= 0 || rows > 4096 ||
        cols <= 0 || cols > 4096) return -1;
    if (groups == 1)
        return unpack_codes(data, bytes, freq, reinterpret_cast<uint8_t *>(output), rows*cols);
    if (!lengths || groups != (bins ? 16 : 8) || cols % groups != 0) return -1;
    std::unique_ptr<int[]> order(new (std::nothrow) int[cols]);
    int width = cols/groups;
    std::unique_ptr<int8_t[]> chunk(new (std::nothrow) int8_t[rows*width]);
    if (!order || !chunk) return -1;
    if (bins) {
        int used[16] = {};
        for (int j=0; j<cols; ++j) {
            int label = (bins[j/2] >> (4*(j%2))) & 15;
            if (used[label] >= width) return -1;
            order[label*width + used[label]++] = j;
        }
    } else {
        if (!col) return -1;
        // Positive binary16 numbers sort in the same order as their bit patterns.
        for (int j=0; j<cols; ++j)
            if (col[j] == 0 || col[j] >= 0x7c00) return -1;
        std::iota(order.get(), order.get()+cols, 0);
        std::sort(order.get(), order.get()+cols, [col](int a, int b) {
            return col[a] == col[b] ? a < b : col[a] < col[b];
        });
    }
    for (int g=0; g<groups; ++g) {
        int n = lengths[g];
        if (n < 4 || n > bytes) return -1;
        if (unpack_codes(data, n, freq+256*g, reinterpret_cast<uint8_t *>(chunk.get()), rows*width))
            return -1;
        for (int i=0; i<rows; ++i)
            for (int j=0; j<width; ++j)
                output[i*cols+order[g*width+j]] = chunk[i*width+j];
        data += n;
        bytes -= n;
    }
    return bytes == 0 ? 0 : -1;
}

extern "C" int haas_unpack_matrix(const uint8_t *data, int bytes, const uint16_t *freq,
                                  const int32_t *lengths, const uint16_t *col, int groups,
                                  int rows, int cols, int8_t *output) {
    return unpack_matrix(data, bytes, freq, lengths, col, groups, rows, cols, output, nullptr);
}

extern "C" int haas_unpack_indexed(const uint8_t *data, int bytes, const uint16_t *freq,
                                   const int32_t *lengths, const uint8_t *bins,
                                   int rows, int cols, int8_t *output) {
    if (!bins) return -1;
    return unpack_matrix(data, bytes, freq, lengths, nullptr, 16, rows, cols, output, bins);
}
