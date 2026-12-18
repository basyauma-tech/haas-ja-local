#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Buffers are little-endian, contiguous and suitably aligned. 'freq' contains
// groups * 256 uint16 values; 'lengths' contains groups int32 values.
// 'col' is the raw binary16 column step vector. Use groups=1 and lengths=NULL
// when the tensor has no .lengths field. Output is rows * cols signed bytes.
// All lengths and shapes must be checked against the safetensors header first.
// Returns 0 on success. A nonzero result invalidates the entire output.
// For v2 expand trimmed (groups, 2*k) tables first using haas_expand_freq below.
int haas_unpack_matrix(const uint8_t *data, int bytes, const uint16_t *freq,
                       const int32_t *lengths, const uint16_t *col, int groups,
                       int rows, int cols, int8_t *output);

// With .bins use this entry instead. 16 equal-size groups. One byte holds
// two consecutive column labels (low nibble first). Input size is cols/2.
int haas_unpack_indexed(const uint8_t *data, int bytes, const uint16_t *freq,
                        const int32_t *lengths, const uint8_t *bins,
                        int rows, int cols, int8_t *output);

// Input contains groups * width values, output groups * 256. Separate buffers.
int haas_expand_freq(const uint16_t *input, int groups, int width, uint16_t *output);

#ifdef __cplusplus
}
#endif
