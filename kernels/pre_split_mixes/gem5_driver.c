#include <stdint.h>


#ifndef AME_TOKENS
#define AME_TOKENS 3
#endif
#ifndef AME_INPUT_PROFILE
#define AME_INPUT_PROFILE 0
#endif

enum { tokens = AME_TOKENS };
typedef struct { float *base, *data; int64_t offset, sizes[1], strides[1]; } Mem1;
typedef struct { float *base, *data; int64_t offset, sizes[2], strides[2]; } Mem2;

extern int32_t _mlir_ciface_pre_split_mixes(
    Mem2 *, Mem1 *, Mem1 *, Mem2 *, Mem2 *, Mem2 *);

// Freestanding scalar exp for the math.exp lowering. Range reduction and a
// double-precision series avoid changing the sigmoid formula to base 2.
float expf(float x) {
    if (x != x) return x;
    if (x >= 89.0f) return __builtin_inff();
    if (x <= -104.0f) return 0.0f;
    const double ln2 = 0.69314718055994530942;
    const double q = (double)x / ln2;
    const int k = (int)(q + (q >= 0.0 ? 0.5 : -0.5));
    const double r = (double)x - k * ln2;
    double term = 1.0, sum = 1.0;
    for (int j = 1; j <= 13; ++j) {
        term *= r / j;
        sum += term;
    }
    union { uint64_t bits; double value; } power = {
        .bits = (uint64_t)(k + 1023) << 52
    };
    return (float)(sum * power.value);
}

static Mem2 matrix(float *data, int cols) {
    return (Mem2){data, data, 0, {tokens, cols}, {cols, 1}};
}

extern long guest_write(const char *buffer, unsigned long size);

static int dump(const char *tag, const float *data, unsigned cols) {
    static const char digits[] = "0123456789abcdef";
    char text[5 + 16 * 9];
    char *next = text;
    for (unsigned row = 0; row < tokens; ++row) {
        next = text;
        for (const char *p = tag; *p; ++p) *next++ = *p;
        *next++ = ':';
        for (unsigned col = 0; col < cols; ++col) {
            union { float value; uint32_t bits; } word = {
                .value = data[row * cols + col]
            };
            for (int shift = 28; shift >= 0; shift -= 4)
                *next++ = digits[(word.bits >> shift) & 15];
            *next++ = col + 1 == cols ? '\n' : ',';
        }
        const char *cursor = text;
        while (cursor != next) {
            long written = guest_write(cursor, (unsigned long)(next - cursor));
            if (written == -4) continue;
            if (written <= 0 || written > next - cursor) return 1;
            cursor += written;
        }
    }
    return 0;
}

int main(void) {
    static float x[tokens][24], pre[tokens][4], post[tokens][4];
    static float comb[tokens][16];
    static float scales[3] = AME_SCALE_VALUES;
    static float bias[24] = AME_BASE_VALUES;
    for (int r = 0; r < tokens; ++r) {
#ifndef AME_MODEL_INPUTS
        for (int c = 0; c < 24; ++c)
            if (AME_INPUT_PROFILE == 1)
                x[r][c] = (float)((r * 7 + c * 11) % 31 - 15) / 16.0f;
            else if (AME_INPUT_PROFILE == 2)
                x[r][c] = (float)((r * 17 + c * 5) % 23 - 11) * 4.0f;
            else
                x[r][c] = (float)((r * 13 + c * 3) % 29 - 14) / 8.0f;
#endif
        for (int c = 0; c < 4; ++c) pre[r][c] = post[r][c] = __builtin_nanf("");
        for (int c = 0; c < 16; ++c) comb[r][c] = __builtin_nanf("");
    }
#ifdef AME_MODEL_INPUTS
    AME_COPY(x, input_mixes);
    AME_COPY(scales, mhc_scale);
    AME_COPY(bias, mhc_base);
#endif
    Mem2 mx = matrix(&x[0][0], 24);
    Mem1 ms = {scales, scales, 0, {3}, {1}};
    Mem1 mb = {bias, bias, 0, {24}, {1}};
    Mem2 mp = matrix(&pre[0][0], 4), mq = matrix(&post[0][0], 4);
    Mem2 mc = matrix(&comb[0][0], 16);
#ifdef AME_MODEL_INPUTS
    AME_WORK_BEGIN();
#endif
    int status = _mlir_ciface_pre_split_mixes(&mx, &ms, &mb, &mp, &mq, &mc);
#ifdef AME_MODEL_INPUTS
    AME_WORK_END();
#endif
    if (status) return status;
    int failed = dump("pre", &pre[0][0], 4);
    failed |= dump("post", &post[0][0], 4);
    failed |= dump("comb", &comb[0][0], 16);
    return failed;
}
