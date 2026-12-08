#include <stdint.h>

#ifndef BIG_FUSE_SPLITS
#define BIG_FUSE_SPLITS 3
#endif
#ifndef BIG_FUSE_TOKENS
#define BIG_FUSE_TOKENS 3
#endif
#ifndef BIG_FUSE_HIDDEN
#define BIG_FUSE_HIDDEN 9
#endif

#ifndef BIG_FUSE_PROFILE
#define BIG_FUSE_PROFILE 0
#endif

// 用不同的分片、token 和 hidden 大小复跑，输入都由相同规则生成。
enum { splits = BIG_FUSE_SPLITS, tokens = BIG_FUSE_TOKENS, hidden = BIG_FUSE_HIDDEN };
typedef struct { void *base, *data; int64_t offset, sizes[1], strides[1]; } Mem1;
typedef struct { void *base, *data; int64_t offset, sizes[2], strides[2]; } Mem2;
typedef struct { void *base, *data; int64_t offset, sizes[3], strides[3]; } Mem3;

extern int32_t _mlir_ciface_pre_big_fuse(
    Mem3 *, Mem2 *, Mem1 *, Mem1 *, Mem3 *, Mem2 *, Mem2 *, Mem2 *);
extern long guest_write(const char *buffer, unsigned long size);

// 供 MLIR 的 math.exp 降低后调用。沿用 pre_split_mixes 的标量范围缩减和级数。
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
static Mem2 matrix(void *data, int rows, int cols) {
    return (Mem2){data, data, 0, {rows, cols}, {cols, 1}};
}

static Mem3 tensor(void *data, int d0, int d1, int d2) {
    return (Mem3){data, data, 0, {d0, d1, d2}, {d1 * d2, d2, 1}};
}

static uint32_t float_bits(float value) {
    union { float value; uint32_t bits; } word = {.value = value};
    return word.bits;
}

static int write_all(const char *first, const char *last) {
    while (first != last) {
        long written = guest_write(first, (unsigned long)(last - first));
        if (written == -4) continue;
        if (written <= 0 || written > last - first) return 1;
        first += written;
    }
    return 0;
}

// 每行输出一个 token。FP32 输出每个元素 8 个十六进制字符，BF16 为 4 个字符。
static int dump(const char *tag, const void *data, unsigned cols, unsigned digits) {
    static const char hex[] = "0123456789abcdef";
    char text[12 + (hidden > 16 ? hidden : 16) * 9 + 1];
    for (unsigned row = 0; row < tokens; ++row) {
        char *next = text;
        for (const char *p = tag; *p; ++p) *next++ = *p;
        *next++ = ':';
        for (unsigned col = 0; col < cols; ++col) {
            unsigned i = row * cols + col;
            uint32_t bits = digits == 8 ? float_bits(((const float *)data)[i])
                                        : ((const uint16_t *)data)[i];
            for (unsigned nibble = digits; nibble > 0; --nibble)
                *next++ = hex[(bits >> (4 * (nibble - 1))) & 15];
            *next++ = col + 1 == cols ? '\n' : ',';
        }
        if (write_all(text, next)) return 1;
    }
    return 0;
}

int main(void) {
    static float mul[splits][tokens][24], sq[splits][tokens], bias[24];
    static float post[tokens][4], comb[tokens][16];
    static float scale[3] = {0.5f, -0.75f, 1.25f};
    static uint16_t layer[tokens][hidden];
#ifdef AME_MODEL_INPUTS
    // The model residual is read-only. Avoid a second copy in guest physical
    // memory: the largest cases cannot fit both copies in the Atomic topology.
    _Static_assert(sizeof(ame_input_residual) == sizeof(uint16_t[tokens][4][hidden]),
                   "residual size mismatch");
    void *const residual = (void *)ame_input_residual;
#else
    static uint16_t residual[tokens][4][hidden];
#endif

    // 构造可复现的内核级输入：分片投影、分片平方和、scale、bias 和 BF16 残差。
    // 分片平方和覆盖四个残差通道，总和对应本 token 的残差平方和。
    for (int t = 0; t < tokens; ++t) {
#ifndef AME_MODEL_INPUTS
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < hidden; ++j) {
                float x = ((t * 7 + k * 5 + j * 3) % 23 - 11) / 16.0f;
                residual[t][k][j] = (uint16_t)(float_bits(x) >> 16);
                sq[(k * hidden + j) % splits][t] += x * x;
            }
        for (int s = 0; s < splits; ++s)
            for (int j = 0; j < 24; ++j)
                mul[s][t][j] = ((s * 5 + t * 13 + j * 3) % 29 - 14) / 32.0f;

        // 预填 NaN，使宿主侧能发现漏写的位置。
#endif
        for (int j = 0; j < 4; ++j) post[t][j] = __builtin_nanf("");
        for (int j = 0; j < 16; ++j) comb[t][j] = __builtin_nanf("");
        for (int j = 0; j < hidden; ++j) layer[t][j] = 0x7fc0;
    }
#ifndef AME_MODEL_INPUTS
    if (BIG_FUSE_PROFILE == 1) {
        scale[0] = 0.0f;
        scale[1] = 1.5f;
        scale[2] = -0.5f;
    } else if (BIG_FUSE_PROFILE == 2) {
        scale[0] = -1.25f;
        scale[1] = 0.0f;
        scale[2] = 2.0f;
    }
    for (int j = 0; j < 24; ++j)
        bias[j] = BIG_FUSE_PROFILE == 0 ? (j % 9 - 4) / 16.0f
             : ((j * (BIG_FUSE_PROFILE + 4) + BIG_FUSE_PROFILE) % 23 - 11) / 8.0f;

#endif
#ifdef AME_MODEL_INPUTS
    AME_COPY(mul, gemm_out_mul);
    AME_COPY(sq, gemm_out_sqrsum);
    AME_COPY(scale, mhc_scale);
    AME_COPY(bias, mhc_base);
#endif
    Mem3 mm = tensor(mul, splits, tokens, 24);
    Mem2 mq = matrix(sq, splits, tokens);
    Mem1 ms = {scale, scale, 0, {3}, {1}};
    Mem1 mb = {bias, bias, 0, {24}, {1}};
    Mem3 mr = tensor(residual, tokens, 4, hidden);
    Mem2 mp = matrix(post, tokens, 4);
    Mem2 mc = matrix(comb, tokens, 16);
    Mem2 ml = matrix(layer, tokens, hidden);
#ifdef AME_MODEL_INPUTS
    AME_WORK_BEGIN();
#endif
    int status = _mlir_ciface_pre_big_fuse(&mm, &mq, &ms, &mb, &mr, &mp, &mc, &ml);
#ifdef AME_MODEL_INPUTS
    AME_WORK_END();
#endif
    if (status) return status;
    return dump("post_mix", post, 4, 8) || dump("comb_mix", comb, 16, 8)
        || dump("layer_input", layer, hidden, 4);
}
