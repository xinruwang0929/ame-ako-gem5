// 017: parent 016. Dispatch on the row width at the function entry: wide rows take the tile path, narrow rows the scalar loop of 013.
// 009: parent 008. Unroll only the aligned wide-row BF16 fast path to four columns.
// 002: parent 001 (compiled 20-round source). Correctness-only pre expf repair.
// Sinkhorn 候选，父版本是直接访存版（pre_big_fuse.step3_direct.mlir）。
// Sinkhorn 第 2–10 轮在 4x4 tile 上做：每次行/列归一化是 归约 → 加 eps → 取倒 → 相乘。
// 归一化顺序、轮数和 epsilon 位置与原始版相同；首轮 softmax 和第一次列归一化保持标量不变。
// 除法变为"取倒再乘"，只影响 comb_mix。
// 首轮 softmax 和 post 的 sigmoid 用 tile 上的 ame.mexp2.ew / ame.mrec.ew 计算；
// pre 的 sigmoid 保持标量 expf 不变，因为它进入 layer_input 的 BF16 精确输出。
// comb 的结果在描述符为偏移 0、行步长 16、列步长 1 时用 ame.mss.st 直接写回原矩阵，
// 该 token 的一行是连续的 64 字节；其余布局保留带边界检查的标量写出。
// scale/bias tile 的打包仍每个列组一次；块内用两条指令从已打包的缓冲区载入，
// 取代后端对跨循环 tile 的 7 条溢出恢复。每个 AME 操作的 seed 只使用一次。
// pre_apply 的四个通道显式展开，pre 值不再随 hidden 元素重载；
// mul 的分片求和以分片为外循环、四个通道各一个累加器，求和顺序与原始版一致。
// 每个 token 自己的 RMS、分片归约和中间结果都保留。
// 固定 mhc_mult=4，N、H、分片数由 memref 传入。RMS/pre/Sinkhorn eps=1e-6，
// post 系数为 2，Sinkhorn 共 10 轮。残差输入和 layer_input 使用 BF16 的 i16 原始位模式。
// 015: 残差用的 BF16 tile；一个 4x4 tile = 4 个通道 × 4 个 hidden 元素。
!tilebf = !llvm.target<"riscv.ztt.matrix", bf16, 4, 4>
!tile = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>

module {

  // Table entries encode 2^(j/32), with j removed from the exponent
  // bits so a single integer add can apply the complete scale.
  memref.global "private" constant @pre_exp2_scale : memref<32xi64> = dense<[4607182418800017408, 4607140297302181236, 4607100335213349135, 4607062579818421073, 4607027079437701499, 4606993883449571754, 4606963042313658936, 4606934607594512097, 4606908631985796885, 4606885169335019979, 4606864274668794914, 4606846004218661165, 4606830415447468583, 4606817567076339586, 4606807519112221737, 4606800332876043653, 4606796071031487437, 4606794797614391156, 4606796578062795143, 4606801479247646227, 4606809569504174299, 4606820918663955941, 4606835598087680144, 4606853680698631517, 4606875241016906669, 4606900355194379847, 4606929101050434204, 4606961558108475497, 4606997807633245319, 4607037932668951391, 4607082018078232794, 4607130150581978432]>

  // Match the scalar expf evaluation used by the current PyTorch CPU
  // reference: range reduction by 32*log2(e), cubic reconstruction with
  // FP64 FMA, then one FP32 rounding. See glibc sysdeps/ieee754/flt-32/e_expf.c
  // and e_exp2f_data.c for the algorithm/coefficients. This is not a
  // correctly rounded expf for every input, nor a claim about other libms.
  func.func private @pre_exp_reference_f32(%x: f32) -> f32 {
    %high = arith.constant 89.0 : f32
    %low = arith.constant -104.0 : f32
    %inf = arith.constant 0x7F800000 : f32
    %zero = arith.constant 0.0 : f32
    %above = arith.cmpf oge, %x, %high : f32
    %below = arith.cmpf ole, %x, %low : f32
    %nan = arith.cmpf uno, %x, %x : f32
    %outside = arith.ori %above, %below : i1
    %special = arith.ori %outside, %nan : i1
    %result = scf.if %special -> (f32) {
      %bound = arith.select %above, %inf, %zero : f32
      %value = arith.select %nan, %x, %bound : f32
      scf.yield %value : f32
    } else {
      %x64 = arith.extf %x : f32 to f64
      %log2e32 = arith.constant 0x40471547652B82FE : f64
      %shift = arith.constant 0x4338000000000000 : f64
      %one = arith.constant 1.0 : f64
      %c1 = arith.constant 0x3F962E42FF0C52D6 : f64
      %c2 = arith.constant 0x3F2EBFCE50FAC4F3 : f64
      %c3 = arith.constant 0x3EBC6AF84B912394 : f64
      %mask = arith.constant 31 : i64
      %bits47 = arith.constant 47 : i64
      %shifted = llvm.intr.fma(%x64, %log2e32, %shift) : (f64, f64, f64) -> f64
      %k = arith.subf %shifted, %shift : f64
      %minus_k = arith.negf %k : f64
      %r = llvm.intr.fma(%x64, %log2e32, %minus_k) : (f64, f64, f64) -> f64
      %ki = arith.bitcast %shifted : f64 to i64
      %j = arith.andi %ki, %mask : i64
      %index = arith.index_cast %j : i64 to index
      %table = memref.get_global @pre_exp2_scale : memref<32xi64>
      %entry = memref.load %table[%index] : memref<32xi64>
      %scale_exp = arith.shli %ki, %bits47 : i64
      %scale_bits = arith.addi %entry, %scale_exp : i64
      %scale = arith.bitcast %scale_bits : i64 to f64
      %r2 = arith.mulf %r, %r : f64
      %hi = llvm.intr.fma(%c3, %r, %c2) : (f64, f64, f64) -> f64
      %lo = llvm.intr.fma(%c1, %r, %one) : (f64, f64, f64) -> f64
      %poly = llvm.intr.fma(%hi, %r2, %lo) : (f64, f64, f64) -> f64
      %scaled = arith.mulf %scale, %poly : f64
      %value = arith.truncf %scaled : f64 to f32
      scf.yield %value : f32
    }
    return %result : f32
  }

  // Sinkhorn 的普通归一化步骤。首轮行归一化有不同的 epsilon 位置，在主函数单独实现。
  func.func private @normalize_axis(%cm: memref<4x4xf32>, %eps: f32) {
    %zero = arith.constant 0.0 : f32
    // 012: 链接器紧密排布函数、不加对齐填充，本函数入口恒为 2 mod 4，69 条四字节指令全部跨界取指。
    // 入口放一条两字节压缩 nop，使后续指令从四字节边界开始。
    %na_pad0 = llvm.inline_asm has_side_effects "c.nop 1\n", "=r,~{memory}" : () -> (i32)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    // Column 0: preserve the four additions (including +0) and each division.
    %v0_0 = memref.load %cm[%c0, %c0] : memref<4x4xf32>
    %s0_0 = arith.addf %zero, %v0_0 : f32
    %v1_0 = memref.load %cm[%c1, %c0] : memref<4x4xf32>
    %s1_0 = arith.addf %s0_0, %v1_0 : f32
    %v2_0 = memref.load %cm[%c2, %c0] : memref<4x4xf32>
    %s2_0 = arith.addf %s1_0, %v2_0 : f32
    %v3_0 = memref.load %cm[%c3, %c0] : memref<4x4xf32>
    %s3_0 = arith.addf %s2_0, %v3_0 : f32
    %d0 = arith.addf %s3_0, %eps : f32
    %q0_0 = arith.divf %v0_0, %d0 : f32
    memref.store %q0_0, %cm[%c0, %c0] : memref<4x4xf32>
    %q1_0 = arith.divf %v1_0, %d0 : f32
    memref.store %q1_0, %cm[%c1, %c0] : memref<4x4xf32>
    %q2_0 = arith.divf %v2_0, %d0 : f32
    memref.store %q2_0, %cm[%c2, %c0] : memref<4x4xf32>
    %q3_0 = arith.divf %v3_0, %d0 : f32
    memref.store %q3_0, %cm[%c3, %c0] : memref<4x4xf32>
    // Column 1: preserve the four additions (including +0) and each division.
    %v0_1 = memref.load %cm[%c0, %c1] : memref<4x4xf32>
    %s0_1 = arith.addf %zero, %v0_1 : f32
    %v1_1 = memref.load %cm[%c1, %c1] : memref<4x4xf32>
    %s1_1 = arith.addf %s0_1, %v1_1 : f32
    %v2_1 = memref.load %cm[%c2, %c1] : memref<4x4xf32>
    %s2_1 = arith.addf %s1_1, %v2_1 : f32
    %v3_1 = memref.load %cm[%c3, %c1] : memref<4x4xf32>
    %s3_1 = arith.addf %s2_1, %v3_1 : f32
    %d1 = arith.addf %s3_1, %eps : f32
    %q0_1 = arith.divf %v0_1, %d1 : f32
    memref.store %q0_1, %cm[%c0, %c1] : memref<4x4xf32>
    %q1_1 = arith.divf %v1_1, %d1 : f32
    memref.store %q1_1, %cm[%c1, %c1] : memref<4x4xf32>
    %q2_1 = arith.divf %v2_1, %d1 : f32
    memref.store %q2_1, %cm[%c2, %c1] : memref<4x4xf32>
    %q3_1 = arith.divf %v3_1, %d1 : f32
    memref.store %q3_1, %cm[%c3, %c1] : memref<4x4xf32>
    // Column 2: preserve the four additions (including +0) and each division.
    %v0_2 = memref.load %cm[%c0, %c2] : memref<4x4xf32>
    %s0_2 = arith.addf %zero, %v0_2 : f32
    %v1_2 = memref.load %cm[%c1, %c2] : memref<4x4xf32>
    %s1_2 = arith.addf %s0_2, %v1_2 : f32
    %v2_2 = memref.load %cm[%c2, %c2] : memref<4x4xf32>
    %s2_2 = arith.addf %s1_2, %v2_2 : f32
    %v3_2 = memref.load %cm[%c3, %c2] : memref<4x4xf32>
    %s3_2 = arith.addf %s2_2, %v3_2 : f32
    %d2 = arith.addf %s3_2, %eps : f32
    %q0_2 = arith.divf %v0_2, %d2 : f32
    memref.store %q0_2, %cm[%c0, %c2] : memref<4x4xf32>
    %q1_2 = arith.divf %v1_2, %d2 : f32
    memref.store %q1_2, %cm[%c1, %c2] : memref<4x4xf32>
    %q2_2 = arith.divf %v2_2, %d2 : f32
    memref.store %q2_2, %cm[%c2, %c2] : memref<4x4xf32>
    %q3_2 = arith.divf %v3_2, %d2 : f32
    memref.store %q3_2, %cm[%c3, %c2] : memref<4x4xf32>
    // Column 3: preserve the four additions (including +0) and each division.
    %v0_3 = memref.load %cm[%c0, %c3] : memref<4x4xf32>
    %s0_3 = arith.addf %zero, %v0_3 : f32
    %v1_3 = memref.load %cm[%c1, %c3] : memref<4x4xf32>
    %s1_3 = arith.addf %s0_3, %v1_3 : f32
    %v2_3 = memref.load %cm[%c2, %c3] : memref<4x4xf32>
    %s2_3 = arith.addf %s1_3, %v2_3 : f32
    %v3_3 = memref.load %cm[%c3, %c3] : memref<4x4xf32>
    %s3_3 = arith.addf %s2_3, %v3_3 : f32
    %d3 = arith.addf %s3_3, %eps : f32
    %q0_3 = arith.divf %v0_3, %d3 : f32
    memref.store %q0_3, %cm[%c0, %c3] : memref<4x4xf32>
    %q1_3 = arith.divf %v1_3, %d3 : f32
    memref.store %q1_3, %cm[%c1, %c3] : memref<4x4xf32>
    %q2_3 = arith.divf %v2_3, %d3 : f32
    memref.store %q2_3, %cm[%c2, %c3] : memref<4x4xf32>
    %q3_3 = arith.divf %v3_3, %d3 : f32
    memref.store %q3_3, %cm[%c3, %c3] : memref<4x4xf32>
    // 012: return 前再放一条两字节压缩 nop。函数总长变化 4 字节，pre_big_fuse 及其后所有代码地址不变。
    %na_pad1 = llvm.inline_asm has_side_effects "c.nop 1\n", "=r,~{memory}" : () -> (i32)
    return
  }

  func.func @pre_big_fuse(
      %mul: memref<?x?x24xf32>, %sq: memref<?x?xf32>, %scale: memref<3xf32>,
      %bias: memref<24xf32>, %residual: memref<?x4x?xi16>, %post: memref<?x4xf32>,
      %comb: memref<?x16xf32>, %layer: memref<?x?xi16>) -> i32 attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c10 = arith.constant 20 : index
    // 每块的 token 数。
    %block = arith.constant 4 : index
    %two_i = arith.constant 2 : index
    %rf_wide_bytes = arith.constant 256 : index
    %z = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %two = arith.constant 2.0 : f32
    %eps = arith.constant 1.0e-6 : f32
    %i0 = arith.constant 0 : i32
    %i1 = arith.constant 1 : i32
    %mask = arith.constant 1 : i64
    %zero64 = arith.constant 0 : i64
    %desc = arith.constant 540016928 : i64 // FP32，舍入到最近且偶数优先。
    // 015: BF16 类型描述符；与 FP32 描述符只差位宽字段，rounding 字段为 0（舍入到最近且偶数优先）。
    %desc_bf = arith.constant 540016912 : i64
    %sh16 = arith.constant 16 : i32
    %round_bias = arith.constant 32767 : i32
    %inf_bits = arith.constant 2139095040 : i32
    %mag_mask = arith.constant 2147483647 : i32
    %quiet = arith.constant 64 : i16
    %splits = memref.dim %mul, %c0 : memref<?x?x24xf32>
    %tokens = memref.dim %mul, %c1 : memref<?x?x24xf32>
    %hidden = memref.dim %residual, %c2 : memref<?x4x?xi16>
    %rms_count = arith.muli %hidden, %c4 : index
    %rms_count64 = arith.index_cast %rms_count : index to i64
    %rms_count_f = arith.uitofp %rms_count64 : i64 to f32
    %rows = arith.constant false

    // comb 直接写出的合法性检查，每次调用只做一次。
    // 条件：偏移为 0，行步长为 16 个元素（64 字节），列步长为 1；元素对齐由类型保证为 4 字节。
    // 满足时第 tok 行恰好是从 base + tok*64 起的连续 64 字节，tok < tokens 由循环上界保证。
    %c16 = arith.constant 16 : index
    %comb_base, %comb_off, %comb_dim0, %comb_dim1, %comb_st0, %comb_st1 = memref.extract_strided_metadata %comb : memref<?x16xf32> -> memref<f32>, index, index, index, index, index
    %comb_off_ok = arith.cmpi eq, %comb_off, %c0 : index
    %comb_st0_ok = arith.cmpi eq, %comb_st0, %c16 : index
    %comb_st1_ok = arith.cmpi eq, %comb_st1, %c1 : index
    %comb_ok1 = arith.andi %comb_off_ok, %comb_st0_ok : i1
    %comb_direct = arith.andi %comb_ok1, %comb_st1_ok : i1
    %comb_bi = memref.extract_aligned_pointer_as_index %comb_base : memref<f32> -> index
    // 一行 16 个 FP32 的字节数，以及 mss.st 四个 16 字节段之间的字节步长。
    %comb_row_bytes = arith.constant 64 : index
    %comb_seg_stride = arith.constant 16 : i64

    // 复用四个栈 tile。s 和 b 在每个列组开头打包一次，a 和 cm 在块内使用。
    // 块内每个 token 的 RMS 和 pre 值各占一行。
    %a = memref.alloca() alignment = 64 : memref<4x4xf32>
    %s = memref.alloca() alignment = 64 : memref<4x4xf32>
    %b = memref.alloca() alignment = 64 : memref<4x4xf32>
    %cm = memref.alloca() alignment = 64 : memref<4x4xf32>
    // 常数 tile，每次调用填充一次：epsilon、log2(e)、-log2(e)、1。
    %epb = memref.alloca() alignment = 64 : memref<4x4xf32>
    %lgb = memref.alloca() alignment = 64 : memref<4x4xf32>
    %nlb = memref.alloca() alignment = 64 : memref<4x4xf32>
    %onb = memref.alloca() alignment = 64 : memref<4x4xf32>
    %log2e = arith.constant 1.4426950408889634 : f32
    %neg_log2e = arith.constant -1.4426950408889634 : f32
    %pre = memref.alloca() alignment = 16 : memref<4x4xf32>
    // 015: 残差 tile 的乘子 tile（行 = 通道）、32 字节的结果 tile 缓冲、全零 FP32 tile。
    %pt = memref.alloca() alignment = 64 : memref<4x4xf32>
    %obt = memref.alloca() alignment = 64 : memref<4x4xi16>
    %zt = memref.alloca() alignment = 64 : memref<4x4xf32>
    %rms_blk = memref.alloca() alignment = 16 : memref<4xf32>
    // 013: 每个 token 的 RMS 只计算一次，按 token 下标保存，供三个列组共用。
    %rms_all = memref.alloca(%tokens) alignment = 16 : memref<?xf32>
    %ai = memref.extract_aligned_pointer_as_index %a : memref<4x4xf32> -> index
    %si = memref.extract_aligned_pointer_as_index %s : memref<4x4xf32> -> index
    %bi = memref.extract_aligned_pointer_as_index %b : memref<4x4xf32> -> index
    %ci = memref.extract_aligned_pointer_as_index %cm : memref<4x4xf32> -> index
    %a64 = arith.index_cast %ai : index to i64
    %s64 = arith.index_cast %si : index to i64
    %b64 = arith.index_cast %bi : index to i64
    %c64 = arith.index_cast %ci : index to i64
    %ap = llvm.inttoptr %a64 : i64 to !llvm.ptr
    %sp = llvm.inttoptr %s64 : i64 to !llvm.ptr
    %bp = llvm.inttoptr %b64 : i64 to !llvm.ptr
    %cp = llvm.inttoptr %c64 : i64 to !llvm.ptr
    %epi = memref.extract_aligned_pointer_as_index %epb : memref<4x4xf32> -> index
    %ep64 = arith.index_cast %epi : index to i64
    %ep = llvm.inttoptr %ep64 : i64 to !llvm.ptr
    %lgi = memref.extract_aligned_pointer_as_index %lgb : memref<4x4xf32> -> index
    %nli = memref.extract_aligned_pointer_as_index %nlb : memref<4x4xf32> -> index
    %oni = memref.extract_aligned_pointer_as_index %onb : memref<4x4xf32> -> index
    %lg64 = arith.index_cast %lgi : index to i64
    %nl64 = arith.index_cast %nli : index to i64
    %on64 = arith.index_cast %oni : index to i64
    %lgp = llvm.inttoptr %lg64 : i64 to !llvm.ptr
    %nlp = llvm.inttoptr %nl64 : i64 to !llvm.ptr
    %onp = llvm.inttoptr %on64 : i64 to !llvm.ptr
    // 015: 三个新缓冲的 64 字节对齐指针。
    %pti = memref.extract_aligned_pointer_as_index %pt : memref<4x4xf32> -> index
    %pt64 = arith.index_cast %pti : index to i64
    %ptp = llvm.inttoptr %pt64 : i64 to !llvm.ptr
    %obti = memref.extract_aligned_pointer_as_index %obt : memref<4x4xi16> -> index
    %obt64 = arith.index_cast %obti : index to i64
    %obtp = llvm.inttoptr %obt64 : i64 to !llvm.ptr
    %zti = memref.extract_aligned_pointer_as_index %zt : memref<4x4xf32> -> index
    %zt64 = arith.index_cast %zti : index to i64
    %ztp = llvm.inttoptr %zt64 : i64 to !llvm.ptr

    // 只获取一次 AME。所有权失败时返回 1，驱动不会导出输出。
    %owner = ame.acquire %zero64 : (i64) -> i64
    %bit = arith.andi %owner, %mask : i64
    %owned = arith.cmpi ne, %bit, %zero64 : i64
    %status = scf.if %owned -> (i32) {
      // 四个常数 tile 的 16 个元素各自相同。
      scf.for %er = %c0 to %c4 step %c1 {
        scf.for %ec = %c0 to %c4 step %c1 {
          memref.store %eps, %epb[%er, %ec] : memref<4x4xf32>
          memref.store %log2e, %lgb[%er, %ec] : memref<4x4xf32>
          memref.store %neg_log2e, %nlb[%er, %ec] : memref<4x4xf32>
          memref.store %one, %onb[%er, %ec] : memref<4x4xf32>
          // 015: 残差融合用的全零 FP32 tile（每次调用填一次）。
          memref.store %z, %zt[%er, %ec] : memref<4x4xf32>
        }
      }
      // 列组循环在最外层：scale/bias tile 只依赖列组，每个列组打包一次。
      // 013: 每个 token 的 sq 分片平方和与 rsqrt(S / (4H) + eps) 只依赖 token，
      // 与列组无关。此处每个 token 计算一次；运算顺序与原来的两处完全相同。
      scf.for %rt = %c0 to %tokens step %c1 {
        %sumsq = scf.for %split = %c0 to %splits step %c1 iter_args(%acc = %z) -> (f32) {
          %term = memref.load %sq[%split, %rt] : memref<?x?xf32>
          %next = arith.addf %acc, %term : f32
          scf.yield %next : f32
        }
        %mean = arith.divf %sumsq, %rms_count_f : f32
        %rms_arg = arith.addf %mean, %eps : f32
        %root = llvm.intr.sqrt(%rms_arg) : (f32) -> f32
        %rms = arith.divf %one, %root : f32
        memref.store %rms, %rms_all[%rt] : memref<?xf32>
      }
      scf.for %group = %c0 to %c3 step %c1 {
        %factor = memref.load %scale[%group] : memref<3xf32>
        %is_comb = arith.cmpi eq, %group, %c2 : index
        %base = arith.muli %group, %c4 : index

        // scale tile 的 16 个元素都是该组的系数。bias tile 在 comb 组按原始下标铺满，
        // 在 pre/post 组每行都是该组的 4 个偏置；超出 valid 的行不会被读取。
        scf.for %r = %c0 to %c4 step %c1 {
          %row_base = arith.muli %r, %c4 : index
          scf.for %c = %c0 to %c4 step %c1 {
            %col_in_group = arith.addi %row_base, %c : index
            %col = arith.select %is_comb, %col_in_group, %c : index
            %j = arith.addi %base, %col : index
            %bias_j = memref.load %bias[%j] : memref<24xf32>
            memref.store %factor, %s[%r, %c] : memref<4x4xf32>
            memref.store %bias_j, %b[%r, %c] : memref<4x4xf32>
          }
        }
        // 每块处理 4 个 token，最后一块可能只剩 1、2 或 3 个。
        scf.for %t0 = %c0 to %tokens step %block {
          %left = arith.subi %tokens, %t0 : index
          %valid = arith.minsi %left, %block : index
          scf.if %is_comb {
            // comb：块内每个 token 一个完整的 4x4 tile，16 列按原始下标铺满。
            scf.for %ti = %c0 to %valid step %c1 {
              %tok = arith.addi %t0, %ti : index
              // 013: 该 token 的 RMS 已在列组循环之前算过一次，这里直接读取。
              %rms = memref.load %rms_all[%tok] : memref<?xf32>
              // 块内只打包输入 tile。每行四个通道各一个累加器，按分片顺序相加，
              // 每个通道的求和顺序与原始版一致。
              scf.for %r = %c0 to %c4 step %c1 {
                %row_base = arith.muli %r, %c4 : index
                %j0 = arith.addi %base, %row_base : index
                %j1 = arith.addi %j0, %c1 : index
                %j2 = arith.addi %j0, %c2 : index
                %j3 = arith.addi %j0, %c3 : index
                %s0, %s1, %s2, %s3 = scf.for %split = %c0 to %splits step %c1
                    iter_args(%a0 = %z, %a1 = %z, %a2 = %z, %a3 = %z) -> (f32, f32, f32, f32) {
                  %p0 = memref.load %mul[%split, %tok, %j0] : memref<?x?x24xf32>
                  %p1 = memref.load %mul[%split, %tok, %j1] : memref<?x?x24xf32>
                  %p2 = memref.load %mul[%split, %tok, %j2] : memref<?x?x24xf32>
                  %p3 = memref.load %mul[%split, %tok, %j3] : memref<?x?x24xf32>
                  %n0 = arith.addf %a0, %p0 : f32
                  %n1 = arith.addf %a1, %p1 : f32
                  %n2 = arith.addf %a2, %p2 : f32
                  %n3 = arith.addf %a3, %p3 : f32
                  scf.yield %n0, %n1, %n2, %n3 : f32, f32, f32, f32
                }
                %v0 = arith.mulf %s0, %rms : f32
                %v1 = arith.mulf %s1, %rms : f32
                %v2 = arith.mulf %s2, %rms : f32
                %v3 = arith.mulf %s3, %rms : f32
                memref.store %v0, %a[%r, %c0] : memref<4x4xf32>
                memref.store %v1, %a[%r, %c1] : memref<4x4xf32>
                memref.store %v2, %a[%r, %c2] : memref<4x4xf32>
                memref.store %v3, %a[%r, %c3] : memref<4x4xf32>
              }

              // 每个操作的 seed 只用一次：输入、scale、bias 各用一个新的类型 seed 载入，
              // 乘积作为加法的 seed，后端不再插入 tile 拷贝。
              %u_x = llvm.mlir.undef : !tile
              %cfg_x = ame.msettyp %u_x, %desc : (!tile, i64) -> !tile
              %x = ame.mls.rm %cfg_x, %ap : (!tile, !llvm.ptr) -> !tile
              %u_s = llvm.mlir.undef : !tile
              %cfg_s = ame.msettyp %u_s, %desc : (!tile, i64) -> !tile
              %s_tile = ame.mls.rm %cfg_s, %sp : (!tile, !llvm.ptr) -> !tile
              %u_p = llvm.mlir.undef : !tile
              %cfg_p = ame.msettyp %u_p, %desc : (!tile, i64) -> !tile
              %product = ame.mmul.ew %cfg_p, %x, %s_tile : (!tile, !tile, !tile) -> !tile
              %u_b = llvm.mlir.undef : !tile
              %cfg_b = ame.msettyp %u_b, %desc : (!tile, i64) -> !tile
              %b_tile = ame.mls.rm %cfg_b, %bp : (!tile, !llvm.ptr) -> !tile
              %affine = ame.madd.ew %product, %product, %b_tile : (!tile, !tile, !tile) -> !tile
              // Sinkhorn 首轮的稳定 softmax 在 tile 上：行最大值、减、乘 log2(e)、exp2、行求和、
              // 取倒、相乘，再加 epsilon。epsilon 的位置与原始版相同：q = e / sum，然后 q + eps。
              // 指数由 expf(z - max) 变为 2^((z - max) · log2 e)，除法变为乘以倒数。
              %sm_u3 = llvm.mlir.undef : !tile
              %sm_cfg3 = ame.msettyp %sm_u3, %desc : (!tile, i64) -> !tile
              %sm_eps = ame.mls.rm %sm_cfg3, %ep : (!tile, !llvm.ptr) -> !tile
              %sm_u1 = llvm.mlir.undef : !tile
              %sm_cfg1 = ame.msettyp %sm_u1, %desc : (!tile, i64) -> !tile
              %sm_max = ame.mreducemax.row %sm_cfg1, %affine : (!tile, !tile) -> !tile
              // msub.ew seed, a, b 的结果是 b - a：这里是 (affine - max)。
              %sm_shift = ame.msub.ew %sm_max, %sm_max, %affine : (!tile, !tile, !tile) -> !tile
              %sm_u2 = llvm.mlir.undef : !tile
              %sm_cfg2 = ame.msettyp %sm_u2, %desc : (!tile, i64) -> !tile
              %sm_lg = ame.mls.rm %sm_cfg2, %lgp : (!tile, !llvm.ptr) -> !tile
              %sm_arg = ame.mmul.ew %sm_shift, %sm_shift, %sm_lg : (!tile, !tile, !tile) -> !tile
              %sm_exp = ame.mexp2.ew %sm_arg, %sm_arg : (!tile, !tile) -> !tile
              %sm_u4 = llvm.mlir.undef : !tile
              %sm_cfg4 = ame.msettyp %sm_u4, %desc : (!tile, i64) -> !tile
              %sm_sum = ame.mreduceadd.row %sm_cfg4, %sm_exp : (!tile, !tile) -> !tile
              %sm_inv = ame.mrec.ew %sm_sum, %sm_sum : (!tile, !tile) -> !tile
              %sm_q = ame.mmul.ew %sm_inv, %sm_exp, %sm_inv : (!tile, !tile, !tile) -> !tile
              %sm_qe = ame.madd.ew %sm_q, %sm_q, %sm_eps : (!tile, !tile, !tile) -> !tile
              // 首次列归一化仍是标量的 normalize_axis，从栈上读取。
              ame.mss.rm %sm_qe, %cp : (!tile, !llvm.ptr) -> ()
              func.call @normalize_axis(%cm, %eps) : (memref<4x4xf32>, f32) -> ()
              // 20 轮 tile 序列紧跟在 normalize_axis 调用之后。010 的 12 个链接产物中，该序列起于
              // 函数偏移 0x286，四字节指令全部跨界取指。这里插入一条两字节的压缩 nop，
              // 使序列从 0x288 开始；不改变任何计算。
              %tile_align = llvm.inline_asm has_side_effects "c.nop 1\n", "=r,~{memory}" : () -> (i32)
              // 剩余九轮按行、列交替归一化，在 tile 上完成。epsilon 在分母内：v × 1/(sum + eps)。
              // 每个 tile 操作的 seed 只用一次；eps tile 作为操作数在九轮之间保持不变。
              %u_t = llvm.mlir.undef : !tile
              %cfg_t = ame.msettyp %u_t, %desc : (!tile, i64) -> !tile
              %m_in = ame.mls.rm %cfg_t, %cp : (!tile, !llvm.ptr) -> !tile
              %u_e = llvm.mlir.undef : !tile
              %cfg_e = ame.msettyp %u_e, %desc : (!tile, i64) -> !tile
              %eps_tile = ame.mls.rm %cfg_e, %ep : (!tile, !llvm.ptr) -> !tile
              // 第 2 轮的行归一化。
              %u_1r = llvm.mlir.undef : !tile
              %cfg_1r = ame.msettyp %u_1r, %desc : (!tile, i64) -> !tile
              %sum_1r = ame.mreduceadd.row %cfg_1r, %m_in : (!tile, !tile) -> !tile
              %den_1r = ame.madd.ew %sum_1r, %sum_1r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_1r = ame.mrec.ew %den_1r, %den_1r : (!tile, !tile) -> !tile
              %out_1r = ame.mmul.ew %inv_1r, %m_in, %inv_1r : (!tile, !tile, !tile) -> !tile
              // 第 2 轮的列归一化。
              %u_1c = llvm.mlir.undef : !tile
              %cfg_1c = ame.msettyp %u_1c, %desc : (!tile, i64) -> !tile
              %sum_1c = ame.mreduceadd.col %cfg_1c, %out_1r : (!tile, !tile) -> !tile
              %den_1c = ame.madd.ew %sum_1c, %sum_1c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_1c = ame.mrec.ew %den_1c, %den_1c : (!tile, !tile) -> !tile
              %out_1c = ame.mmul.ew %inv_1c, %out_1r, %inv_1c : (!tile, !tile, !tile) -> !tile
              // 第 3 轮的行归一化。
              %u_2r = llvm.mlir.undef : !tile
              %cfg_2r = ame.msettyp %u_2r, %desc : (!tile, i64) -> !tile
              %sum_2r = ame.mreduceadd.row %cfg_2r, %out_1c : (!tile, !tile) -> !tile
              %den_2r = ame.madd.ew %sum_2r, %sum_2r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_2r = ame.mrec.ew %den_2r, %den_2r : (!tile, !tile) -> !tile
              %out_2r = ame.mmul.ew %inv_2r, %out_1c, %inv_2r : (!tile, !tile, !tile) -> !tile
              // 第 3 轮的列归一化。
              %u_2c = llvm.mlir.undef : !tile
              %cfg_2c = ame.msettyp %u_2c, %desc : (!tile, i64) -> !tile
              %sum_2c = ame.mreduceadd.col %cfg_2c, %out_2r : (!tile, !tile) -> !tile
              %den_2c = ame.madd.ew %sum_2c, %sum_2c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_2c = ame.mrec.ew %den_2c, %den_2c : (!tile, !tile) -> !tile
              %out_2c = ame.mmul.ew %inv_2c, %out_2r, %inv_2c : (!tile, !tile, !tile) -> !tile
              // 第 4 轮的行归一化。
              %u_3r = llvm.mlir.undef : !tile
              %cfg_3r = ame.msettyp %u_3r, %desc : (!tile, i64) -> !tile
              %sum_3r = ame.mreduceadd.row %cfg_3r, %out_2c : (!tile, !tile) -> !tile
              %den_3r = ame.madd.ew %sum_3r, %sum_3r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_3r = ame.mrec.ew %den_3r, %den_3r : (!tile, !tile) -> !tile
              %out_3r = ame.mmul.ew %inv_3r, %out_2c, %inv_3r : (!tile, !tile, !tile) -> !tile
              // 第 4 轮的列归一化。
              %u_3c = llvm.mlir.undef : !tile
              %cfg_3c = ame.msettyp %u_3c, %desc : (!tile, i64) -> !tile
              %sum_3c = ame.mreduceadd.col %cfg_3c, %out_3r : (!tile, !tile) -> !tile
              %den_3c = ame.madd.ew %sum_3c, %sum_3c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_3c = ame.mrec.ew %den_3c, %den_3c : (!tile, !tile) -> !tile
              %out_3c = ame.mmul.ew %inv_3c, %out_3r, %inv_3c : (!tile, !tile, !tile) -> !tile
              // 第 5 轮的行归一化。
              %u_4r = llvm.mlir.undef : !tile
              %cfg_4r = ame.msettyp %u_4r, %desc : (!tile, i64) -> !tile
              %sum_4r = ame.mreduceadd.row %cfg_4r, %out_3c : (!tile, !tile) -> !tile
              %den_4r = ame.madd.ew %sum_4r, %sum_4r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_4r = ame.mrec.ew %den_4r, %den_4r : (!tile, !tile) -> !tile
              %out_4r = ame.mmul.ew %inv_4r, %out_3c, %inv_4r : (!tile, !tile, !tile) -> !tile
              // 第 5 轮的列归一化。
              %u_4c = llvm.mlir.undef : !tile
              %cfg_4c = ame.msettyp %u_4c, %desc : (!tile, i64) -> !tile
              %sum_4c = ame.mreduceadd.col %cfg_4c, %out_4r : (!tile, !tile) -> !tile
              %den_4c = ame.madd.ew %sum_4c, %sum_4c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_4c = ame.mrec.ew %den_4c, %den_4c : (!tile, !tile) -> !tile
              %out_4c = ame.mmul.ew %inv_4c, %out_4r, %inv_4c : (!tile, !tile, !tile) -> !tile
              // 第 6 轮的行归一化。
              %u_5r = llvm.mlir.undef : !tile
              %cfg_5r = ame.msettyp %u_5r, %desc : (!tile, i64) -> !tile
              %sum_5r = ame.mreduceadd.row %cfg_5r, %out_4c : (!tile, !tile) -> !tile
              %den_5r = ame.madd.ew %sum_5r, %sum_5r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_5r = ame.mrec.ew %den_5r, %den_5r : (!tile, !tile) -> !tile
              %out_5r = ame.mmul.ew %inv_5r, %out_4c, %inv_5r : (!tile, !tile, !tile) -> !tile
              // 第 6 轮的列归一化。
              %u_5c = llvm.mlir.undef : !tile
              %cfg_5c = ame.msettyp %u_5c, %desc : (!tile, i64) -> !tile
              %sum_5c = ame.mreduceadd.col %cfg_5c, %out_5r : (!tile, !tile) -> !tile
              %den_5c = ame.madd.ew %sum_5c, %sum_5c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_5c = ame.mrec.ew %den_5c, %den_5c : (!tile, !tile) -> !tile
              %out_5c = ame.mmul.ew %inv_5c, %out_5r, %inv_5c : (!tile, !tile, !tile) -> !tile
              // 第 7 轮的行归一化。
              %u_6r = llvm.mlir.undef : !tile
              %cfg_6r = ame.msettyp %u_6r, %desc : (!tile, i64) -> !tile
              %sum_6r = ame.mreduceadd.row %cfg_6r, %out_5c : (!tile, !tile) -> !tile
              %den_6r = ame.madd.ew %sum_6r, %sum_6r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_6r = ame.mrec.ew %den_6r, %den_6r : (!tile, !tile) -> !tile
              %out_6r = ame.mmul.ew %inv_6r, %out_5c, %inv_6r : (!tile, !tile, !tile) -> !tile
              // 第 7 轮的列归一化。
              %u_6c = llvm.mlir.undef : !tile
              %cfg_6c = ame.msettyp %u_6c, %desc : (!tile, i64) -> !tile
              %sum_6c = ame.mreduceadd.col %cfg_6c, %out_6r : (!tile, !tile) -> !tile
              %den_6c = ame.madd.ew %sum_6c, %sum_6c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_6c = ame.mrec.ew %den_6c, %den_6c : (!tile, !tile) -> !tile
              %out_6c = ame.mmul.ew %inv_6c, %out_6r, %inv_6c : (!tile, !tile, !tile) -> !tile
              // 第 8 轮的行归一化。
              %u_7r = llvm.mlir.undef : !tile
              %cfg_7r = ame.msettyp %u_7r, %desc : (!tile, i64) -> !tile
              %sum_7r = ame.mreduceadd.row %cfg_7r, %out_6c : (!tile, !tile) -> !tile
              %den_7r = ame.madd.ew %sum_7r, %sum_7r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_7r = ame.mrec.ew %den_7r, %den_7r : (!tile, !tile) -> !tile
              %out_7r = ame.mmul.ew %inv_7r, %out_6c, %inv_7r : (!tile, !tile, !tile) -> !tile
              // 第 8 轮的列归一化。
              %u_7c = llvm.mlir.undef : !tile
              %cfg_7c = ame.msettyp %u_7c, %desc : (!tile, i64) -> !tile
              %sum_7c = ame.mreduceadd.col %cfg_7c, %out_7r : (!tile, !tile) -> !tile
              %den_7c = ame.madd.ew %sum_7c, %sum_7c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_7c = ame.mrec.ew %den_7c, %den_7c : (!tile, !tile) -> !tile
              %out_7c = ame.mmul.ew %inv_7c, %out_7r, %inv_7c : (!tile, !tile, !tile) -> !tile
              // 第 9 轮的行归一化。
              %u_8r = llvm.mlir.undef : !tile
              %cfg_8r = ame.msettyp %u_8r, %desc : (!tile, i64) -> !tile
              %sum_8r = ame.mreduceadd.row %cfg_8r, %out_7c : (!tile, !tile) -> !tile
              %den_8r = ame.madd.ew %sum_8r, %sum_8r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_8r = ame.mrec.ew %den_8r, %den_8r : (!tile, !tile) -> !tile
              %out_8r = ame.mmul.ew %inv_8r, %out_7c, %inv_8r : (!tile, !tile, !tile) -> !tile
              // 第 9 轮的列归一化。
              %u_8c = llvm.mlir.undef : !tile
              %cfg_8c = ame.msettyp %u_8c, %desc : (!tile, i64) -> !tile
              %sum_8c = ame.mreduceadd.col %cfg_8c, %out_8r : (!tile, !tile) -> !tile
              %den_8c = ame.madd.ew %sum_8c, %sum_8c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_8c = ame.mrec.ew %den_8c, %den_8c : (!tile, !tile) -> !tile
              %out_8c = ame.mmul.ew %inv_8c, %out_8r, %inv_8c : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的行归一化。
              %u_9r = llvm.mlir.undef : !tile
              %cfg_9r = ame.msettyp %u_9r, %desc : (!tile, i64) -> !tile
              %sum_9r = ame.mreduceadd.row %cfg_9r, %out_8c : (!tile, !tile) -> !tile
              %den_9r = ame.madd.ew %sum_9r, %sum_9r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_9r = ame.mrec.ew %den_9r, %den_9r : (!tile, !tile) -> !tile
              %out_9r = ame.mmul.ew %inv_9r, %out_8c, %inv_9r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_9c = llvm.mlir.undef : !tile
              %cfg_9c = ame.msettyp %u_9c, %desc : (!tile, i64) -> !tile
              %sum_9c = ame.mreduceadd.col %cfg_9c, %out_9r : (!tile, !tile) -> !tile
              %den_9c = ame.madd.ew %sum_9c, %sum_9c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_9c = ame.mrec.ew %den_9c, %den_9c : (!tile, !tile) -> !tile
              %out_9c = ame.mmul.ew %inv_9c, %out_9r, %inv_9c : (!tile, !tile, !tile) -> !tile
              %u_10r = llvm.mlir.undef : !tile
              %cfg_10r = ame.msettyp %u_10r, %desc : (!tile, i64) -> !tile
              %sum_10r = ame.mreduceadd.row %cfg_10r, %out_9c : (!tile, !tile) -> !tile
              %den_10r = ame.madd.ew %sum_10r, %sum_10r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_10r = ame.mrec.ew %den_10r, %den_10r : (!tile, !tile) -> !tile
              %out_10r = ame.mmul.ew %inv_10r, %out_9c, %inv_10r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_10c = llvm.mlir.undef : !tile
              %cfg_10c = ame.msettyp %u_10c, %desc : (!tile, i64) -> !tile
              %sum_10c = ame.mreduceadd.col %cfg_10c, %out_10r : (!tile, !tile) -> !tile
              %den_10c = ame.madd.ew %sum_10c, %sum_10c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_10c = ame.mrec.ew %den_10c, %den_10c : (!tile, !tile) -> !tile
              %out_10c = ame.mmul.ew %inv_10c, %out_10r, %inv_10c : (!tile, !tile, !tile) -> !tile
              %u_11r = llvm.mlir.undef : !tile
              %cfg_11r = ame.msettyp %u_11r, %desc : (!tile, i64) -> !tile
              %sum_11r = ame.mreduceadd.row %cfg_11r, %out_10c : (!tile, !tile) -> !tile
              %den_11r = ame.madd.ew %sum_11r, %sum_11r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_11r = ame.mrec.ew %den_11r, %den_11r : (!tile, !tile) -> !tile
              %out_11r = ame.mmul.ew %inv_11r, %out_10c, %inv_11r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_11c = llvm.mlir.undef : !tile
              %cfg_11c = ame.msettyp %u_11c, %desc : (!tile, i64) -> !tile
              %sum_11c = ame.mreduceadd.col %cfg_11c, %out_11r : (!tile, !tile) -> !tile
              %den_11c = ame.madd.ew %sum_11c, %sum_11c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_11c = ame.mrec.ew %den_11c, %den_11c : (!tile, !tile) -> !tile
              %out_11c = ame.mmul.ew %inv_11c, %out_11r, %inv_11c : (!tile, !tile, !tile) -> !tile
              %u_12r = llvm.mlir.undef : !tile
              %cfg_12r = ame.msettyp %u_12r, %desc : (!tile, i64) -> !tile
              %sum_12r = ame.mreduceadd.row %cfg_12r, %out_11c : (!tile, !tile) -> !tile
              %den_12r = ame.madd.ew %sum_12r, %sum_12r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_12r = ame.mrec.ew %den_12r, %den_12r : (!tile, !tile) -> !tile
              %out_12r = ame.mmul.ew %inv_12r, %out_11c, %inv_12r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_12c = llvm.mlir.undef : !tile
              %cfg_12c = ame.msettyp %u_12c, %desc : (!tile, i64) -> !tile
              %sum_12c = ame.mreduceadd.col %cfg_12c, %out_12r : (!tile, !tile) -> !tile
              %den_12c = ame.madd.ew %sum_12c, %sum_12c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_12c = ame.mrec.ew %den_12c, %den_12c : (!tile, !tile) -> !tile
              %out_12c = ame.mmul.ew %inv_12c, %out_12r, %inv_12c : (!tile, !tile, !tile) -> !tile
              %u_13r = llvm.mlir.undef : !tile
              %cfg_13r = ame.msettyp %u_13r, %desc : (!tile, i64) -> !tile
              %sum_13r = ame.mreduceadd.row %cfg_13r, %out_12c : (!tile, !tile) -> !tile
              %den_13r = ame.madd.ew %sum_13r, %sum_13r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_13r = ame.mrec.ew %den_13r, %den_13r : (!tile, !tile) -> !tile
              %out_13r = ame.mmul.ew %inv_13r, %out_12c, %inv_13r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_13c = llvm.mlir.undef : !tile
              %cfg_13c = ame.msettyp %u_13c, %desc : (!tile, i64) -> !tile
              %sum_13c = ame.mreduceadd.col %cfg_13c, %out_13r : (!tile, !tile) -> !tile
              %den_13c = ame.madd.ew %sum_13c, %sum_13c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_13c = ame.mrec.ew %den_13c, %den_13c : (!tile, !tile) -> !tile
              %out_13c = ame.mmul.ew %inv_13c, %out_13r, %inv_13c : (!tile, !tile, !tile) -> !tile
              %u_14r = llvm.mlir.undef : !tile
              %cfg_14r = ame.msettyp %u_14r, %desc : (!tile, i64) -> !tile
              %sum_14r = ame.mreduceadd.row %cfg_14r, %out_13c : (!tile, !tile) -> !tile
              %den_14r = ame.madd.ew %sum_14r, %sum_14r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_14r = ame.mrec.ew %den_14r, %den_14r : (!tile, !tile) -> !tile
              %out_14r = ame.mmul.ew %inv_14r, %out_13c, %inv_14r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_14c = llvm.mlir.undef : !tile
              %cfg_14c = ame.msettyp %u_14c, %desc : (!tile, i64) -> !tile
              %sum_14c = ame.mreduceadd.col %cfg_14c, %out_14r : (!tile, !tile) -> !tile
              %den_14c = ame.madd.ew %sum_14c, %sum_14c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_14c = ame.mrec.ew %den_14c, %den_14c : (!tile, !tile) -> !tile
              %out_14c = ame.mmul.ew %inv_14c, %out_14r, %inv_14c : (!tile, !tile, !tile) -> !tile
              %u_15r = llvm.mlir.undef : !tile
              %cfg_15r = ame.msettyp %u_15r, %desc : (!tile, i64) -> !tile
              %sum_15r = ame.mreduceadd.row %cfg_15r, %out_14c : (!tile, !tile) -> !tile
              %den_15r = ame.madd.ew %sum_15r, %sum_15r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_15r = ame.mrec.ew %den_15r, %den_15r : (!tile, !tile) -> !tile
              %out_15r = ame.mmul.ew %inv_15r, %out_14c, %inv_15r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_15c = llvm.mlir.undef : !tile
              %cfg_15c = ame.msettyp %u_15c, %desc : (!tile, i64) -> !tile
              %sum_15c = ame.mreduceadd.col %cfg_15c, %out_15r : (!tile, !tile) -> !tile
              %den_15c = ame.madd.ew %sum_15c, %sum_15c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_15c = ame.mrec.ew %den_15c, %den_15c : (!tile, !tile) -> !tile
              %out_15c = ame.mmul.ew %inv_15c, %out_15r, %inv_15c : (!tile, !tile, !tile) -> !tile
              %u_16r = llvm.mlir.undef : !tile
              %cfg_16r = ame.msettyp %u_16r, %desc : (!tile, i64) -> !tile
              %sum_16r = ame.mreduceadd.row %cfg_16r, %out_15c : (!tile, !tile) -> !tile
              %den_16r = ame.madd.ew %sum_16r, %sum_16r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_16r = ame.mrec.ew %den_16r, %den_16r : (!tile, !tile) -> !tile
              %out_16r = ame.mmul.ew %inv_16r, %out_15c, %inv_16r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_16c = llvm.mlir.undef : !tile
              %cfg_16c = ame.msettyp %u_16c, %desc : (!tile, i64) -> !tile
              %sum_16c = ame.mreduceadd.col %cfg_16c, %out_16r : (!tile, !tile) -> !tile
              %den_16c = ame.madd.ew %sum_16c, %sum_16c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_16c = ame.mrec.ew %den_16c, %den_16c : (!tile, !tile) -> !tile
              %out_16c = ame.mmul.ew %inv_16c, %out_16r, %inv_16c : (!tile, !tile, !tile) -> !tile
              %u_17r = llvm.mlir.undef : !tile
              %cfg_17r = ame.msettyp %u_17r, %desc : (!tile, i64) -> !tile
              %sum_17r = ame.mreduceadd.row %cfg_17r, %out_16c : (!tile, !tile) -> !tile
              %den_17r = ame.madd.ew %sum_17r, %sum_17r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_17r = ame.mrec.ew %den_17r, %den_17r : (!tile, !tile) -> !tile
              %out_17r = ame.mmul.ew %inv_17r, %out_16c, %inv_17r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_17c = llvm.mlir.undef : !tile
              %cfg_17c = ame.msettyp %u_17c, %desc : (!tile, i64) -> !tile
              %sum_17c = ame.mreduceadd.col %cfg_17c, %out_17r : (!tile, !tile) -> !tile
              %den_17c = ame.madd.ew %sum_17c, %sum_17c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_17c = ame.mrec.ew %den_17c, %den_17c : (!tile, !tile) -> !tile
              %out_17c = ame.mmul.ew %inv_17c, %out_17r, %inv_17c : (!tile, !tile, !tile) -> !tile
              %u_18r = llvm.mlir.undef : !tile
              %cfg_18r = ame.msettyp %u_18r, %desc : (!tile, i64) -> !tile
              %sum_18r = ame.mreduceadd.row %cfg_18r, %out_17c : (!tile, !tile) -> !tile
              %den_18r = ame.madd.ew %sum_18r, %sum_18r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_18r = ame.mrec.ew %den_18r, %den_18r : (!tile, !tile) -> !tile
              %out_18r = ame.mmul.ew %inv_18r, %out_17c, %inv_18r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_18c = llvm.mlir.undef : !tile
              %cfg_18c = ame.msettyp %u_18c, %desc : (!tile, i64) -> !tile
              %sum_18c = ame.mreduceadd.col %cfg_18c, %out_18r : (!tile, !tile) -> !tile
              %den_18c = ame.madd.ew %sum_18c, %sum_18c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_18c = ame.mrec.ew %den_18c, %den_18c : (!tile, !tile) -> !tile
              %out_18c = ame.mmul.ew %inv_18c, %out_18r, %inv_18c : (!tile, !tile, !tile) -> !tile
              %u_19r = llvm.mlir.undef : !tile
              %cfg_19r = ame.msettyp %u_19r, %desc : (!tile, i64) -> !tile
              %sum_19r = ame.mreduceadd.row %cfg_19r, %out_18c : (!tile, !tile) -> !tile
              %den_19r = ame.madd.ew %sum_19r, %sum_19r, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_19r = ame.mrec.ew %den_19r, %den_19r : (!tile, !tile) -> !tile
              %out_19r = ame.mmul.ew %inv_19r, %out_18c, %inv_19r : (!tile, !tile, !tile) -> !tile
              // 第 10 轮的列归一化。
              %u_19c = llvm.mlir.undef : !tile
              %cfg_19c = ame.msettyp %u_19c, %desc : (!tile, i64) -> !tile
              %sum_19c = ame.mreduceadd.col %cfg_19c, %out_19r : (!tile, !tile) -> !tile
              %den_19c = ame.madd.ew %sum_19c, %sum_19c, %eps_tile : (!tile, !tile, !tile) -> !tile
              %inv_19c = ame.mrec.ew %den_19c, %den_19c : (!tile, !tile) -> !tile
              %out_19c = ame.mmul.ew %inv_19c, %out_19r, %inv_19c : (!tile, !tile, !tile) -> !tile
              // 最后一个 tile：%out_19c。
              scf.if %comb_direct {
                // 地址、偏移、步长、对齐和边界已在调用开始时核对：这里只写该 token 的 64 字节。
                %comb_off_bytes = arith.muli %tok, %comb_row_bytes : index
                %comb_addr = arith.addi %comb_bi, %comb_off_bytes : index
                %comb_addr64 = arith.index_cast %comb_addr : index to i64
                %comb_ptr = llvm.inttoptr %comb_addr64 : i64 to !llvm.ptr
                ame.mss.st %out_19c, %comb_ptr, %comb_seg_stride : (!tile, !llvm.ptr, i64) -> ()
              } else {
                // 其余布局：先把 tile 写回栈，再用原来带边界检查语义的标量循环写出。
                ame.mss.rm %out_19c, %cp : (!tile, !llvm.ptr) -> ()
                scf.for %r = %c0 to %c4 step %c1 {
                  %row_base = arith.muli %r, %c4 : index
                  scf.for %c = %c0 to %c4 step %c1 {
                    %j = arith.addi %row_base, %c : index
                    %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                    memref.store %v, %comb[%tok, %j] : memref<?x16xf32>
                  }
                }
              }
            }
          } else {
            // pre/post：块内每个 token 自己的 RMS，按行保存。
            scf.for %r = %c0 to %valid step %c1 {
              %t = arith.addi %t0, %r : index
              // 013: 读取列组循环之前算好的该 token 的 RMS。
              %rms = memref.load %rms_all[%t] : memref<?xf32>
              memref.store %rms, %rms_blk[%r] : memref<4xf32>
            }

            // tile 的第 r 行是块内第 r 个 token，只使用第 base 到 base+3 列。
            // 超出 valid 的行与原始版一样填零。
            %j1 = arith.addi %base, %c1 : index
            %j2 = arith.addi %base, %c2 : index
            %j3 = arith.addi %base, %c3 : index
            scf.for %r = %c0 to %c4 step %c1 {
              %row_active = arith.cmpi slt, %r, %valid : index
              %tok = arith.addi %t0, %r : index
              %rms = memref.load %rms_blk[%r] : memref<4xf32>
              scf.if %row_active {
                %s0, %s1, %s2, %s3 = scf.for %split = %c0 to %splits step %c1
                    iter_args(%a0 = %z, %a1 = %z, %a2 = %z, %a3 = %z) -> (f32, f32, f32, f32) {
                  %p0 = memref.load %mul[%split, %tok, %base] : memref<?x?x24xf32>
                  %p1 = memref.load %mul[%split, %tok, %j1] : memref<?x?x24xf32>
                  %p2 = memref.load %mul[%split, %tok, %j2] : memref<?x?x24xf32>
                  %p3 = memref.load %mul[%split, %tok, %j3] : memref<?x?x24xf32>
                  %n0 = arith.addf %a0, %p0 : f32
                  %n1 = arith.addf %a1, %p1 : f32
                  %n2 = arith.addf %a2, %p2 : f32
                  %n3 = arith.addf %a3, %p3 : f32
                  scf.yield %n0, %n1, %n2, %n3 : f32, f32, f32, f32
                }
                %v0 = arith.mulf %s0, %rms : f32
                %v1 = arith.mulf %s1, %rms : f32
                %v2 = arith.mulf %s2, %rms : f32
                %v3 = arith.mulf %s3, %rms : f32
                memref.store %v0, %a[%r, %c0] : memref<4x4xf32>
                memref.store %v1, %a[%r, %c1] : memref<4x4xf32>
                memref.store %v2, %a[%r, %c2] : memref<4x4xf32>
                memref.store %v3, %a[%r, %c3] : memref<4x4xf32>
              } else {
                memref.store %z, %a[%r, %c0] : memref<4x4xf32>
                memref.store %z, %a[%r, %c1] : memref<4x4xf32>
                memref.store %z, %a[%r, %c2] : memref<4x4xf32>
                memref.store %z, %a[%r, %c3] : memref<4x4xf32>
              }
            }

            %u_x = llvm.mlir.undef : !tile
            %cfg_x = ame.msettyp %u_x, %desc : (!tile, i64) -> !tile
            %x = ame.mls.rm %cfg_x, %ap : (!tile, !llvm.ptr) -> !tile
            %u_s = llvm.mlir.undef : !tile
            %cfg_s = ame.msettyp %u_s, %desc : (!tile, i64) -> !tile
            %s_tile = ame.mls.rm %cfg_s, %sp : (!tile, !llvm.ptr) -> !tile
            %u_p = llvm.mlir.undef : !tile
            %cfg_p = ame.msettyp %u_p, %desc : (!tile, i64) -> !tile
            %product = ame.mmul.ew %cfg_p, %x, %s_tile : (!tile, !tile, !tile) -> !tile
            %u_b = llvm.mlir.undef : !tile
            %cfg_b = ame.msettyp %u_b, %desc : (!tile, i64) -> !tile
            %b_tile = ame.mls.rm %cfg_b, %bp : (!tile, !llvm.ptr) -> !tile
            %affine = ame.madd.ew %product, %product, %b_tile : (!tile, !tile, !tile) -> !tile
            // pre 保持原式 exp(-z) 和除法：它进入 layer_input 的 BF16 精确输出，继续用标量 expf。
            // post 的 sigmoid 在 tile 上按 1 / (1 + 2^(-z·log2 e)) 计算，再乘 2 写出。
            %is_pre = arith.cmpi eq, %group, %c0 : index
            scf.if %is_pre {
              ame.mss.rm %affine, %cp : (!tile, !llvm.ptr) -> ()
              // 每个有效行对应一个 token。
              scf.for %r = %c0 to %valid step %c1 {
                %tok = arith.addi %t0, %r : index
                scf.for %c = %c0 to %c4 step %c1 {
                  %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                  %neg = arith.subf %z, %v : f32
                  %e = func.call @pre_exp_reference_f32(%neg) : (f32) -> f32
                  %den = arith.addf %one, %e : f32
                  %sigmoid = arith.divf %one, %den : f32
                  %p = arith.addf %sigmoid, %eps : f32
                  memref.store %p, %pre[%r, %c] : memref<4x4xf32>
                }
              }

            // 对应 TileLang 的 pre_apply_mix。pre 组算出本块的 pre 后立即对块内每个 token 各做一次。
            // 每个 hidden 列按残差通道顺序累加，hidden 使用真实上界 H。
              %res_base, %res_off, %res_n, %res_channels, %res_h, %res_token_stride, %res_channel_stride, %res_h_stride = memref.extract_strided_metadata %residual : memref<?x4x?xi16> -> memref<i16>, index, index, index, index, index, index, index
              %layer_base, %layer_off, %layer_n, %layer_h, %layer_token_stride, %layer_h_stride = memref.extract_strided_metadata %layer : memref<?x?xi16> -> memref<i16>, index, index, index, index, index
              %res_addr = memref.extract_aligned_pointer_as_index %res_base : memref<i16> -> index
              %layer_addr = memref.extract_aligned_pointer_as_index %layer_base : memref<i16> -> index
              %res_i64 = arith.index_cast %res_addr : index to i64
              %layer_i64 = arith.index_cast %layer_addr : index to i64
              %res_ptr = llvm.inttoptr %res_i64 : i64 to !llvm.ptr
              %layer_ptr = llvm.inttoptr %layer_i64 : i64 to !llvm.ptr
              scf.for %r = %c0 to %valid step %c1 {
                %tok = arith.addi %t0, %r : index
                // 该 token 的四个 pre 值在 h 循环外载入一次，不再随 hidden 元素重载。
                %p0 = memref.load %pre[%r, %c0] : memref<4x4xf32>
                %p1 = memref.load %pre[%r, %c1] : memref<4x4xf32>
                %p2 = memref.load %pre[%r, %c2] : memref<4x4xf32>
                %p3 = memref.load %pre[%r, %c3] : memref<4x4xf32>
                // The identity-layout memrefs have unit hidden stride.
                // Form each token's row bases once, honoring descriptor offsets.
                %rt = arith.muli %tok, %res_token_stride : index
                %r0 = arith.addi %res_off, %rt : index
                %r1 = arith.addi %r0, %res_channel_stride : index
                %r2 = arith.addi %r1, %res_channel_stride : index
                %r3 = arith.addi %r2, %res_channel_stride : index
                %lt = arith.muli %tok, %layer_token_stride : index
                %l0 = arith.addi %layer_off, %lt : index
                %le = arith.addi %l0, %hidden : index
                %lei = arith.index_cast %le : index to i64
                %lep = llvm.getelementptr %layer_ptr[%lei] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                // 017: 按行宽分流，每个 token 判断一次。行字节数 2*H >= 256（H >= 128）走 tile 路径（016），
                // 否则完全沿用 013 的标量路径。两个分支各自以一份完整的标量循环结束，指针对不使用 select。
                %rf_row_bytes = arith.muli %hidden, %two_i : index
                %rf_wide = arith.cmpi uge, %rf_row_bytes, %rf_wide_bytes : index
                scf.if %rf_wide {
                  // 015: tile 版残差融合。每个 4x4 BF16 tile 处理 4 个通道 × 4 个 hidden 元素：
                  // mls.st 载入 → mconv.ew 转 FP32 → mmul.ew 乘以本通道的 pre → madd.ew 加 0.0（规范 -0.0）
                  // → mreduceadd.col 按 c0→c1→c2→c3 顺序跨行求和 → mconv.ew 以 RNE 转 BF16 → mss.rm 存到
                  // 32 字节缓冲，再把第 0 行的 4 个值写进 layer。每步一次 FP32 舍入，与下方标量循环同构。
                  // 只处理前 floor(H/4)*4 个元素，其余留给标量循环。
                  %rf_nblk = arith.divui %hidden, %block : index
                  %rf_full = arith.muli %rf_nblk, %block : index
                  %rf_stride = arith.muli %res_channel_stride, %two_i : index
                  %rf_stride64 = arith.index_cast %rf_stride : index to i64
                  // 乘子 tile：第 c 行全部是本通道的 pre 值。
                  scf.for %rf_tr = %c0 to %c4 step %c1 {
                    %rf_tr4 = arith.muli %rf_tr, %c4 : index
                    %rf_pv = memref.load %pre[%r, %rf_tr] : memref<4x4xf32>
                    scf.for %rf_tc = %c0 to %c4 step %c1 {
                      %rf_cell = arith.addi %rf_tr4, %rf_tc : index
                      %rf_cell64 = arith.index_cast %rf_cell : index to i64
                      %rf_tp = llvm.getelementptr %ptp[%rf_cell64] : (!llvm.ptr, i64) -> !llvm.ptr, f32
                      llvm.store %rf_pv, %rf_tp : f32, !llvm.ptr
                    }
                  }
                  // 016: 全零 FP32 tile 在循环内不变，移到 tile 循环之前载入一次。
                  %rf_hu_z = llvm.mlir.undef : !tile
                  %rf_hcfgz = ame.msettyp %rf_hu_z, %desc : (!tile, i64) -> !tile
                  %rf_zt = ame.mls.rm %rf_hcfgz, %ztp : (!tile, !llvm.ptr) -> !tile
                  scf.for %rf_h0 = %c0 to %rf_full step %block {
                    // 015: 循环体开头有一条两字节填充，使其后的四字节 AME 指令落在 0 mod 4，不跨界取指。
                    %rf_pad = llvm.inline_asm has_side_effects ".option push\n.option norvc\n.p2align 2\n.option pop\n", "=r,~{memory}" : () -> (i32)
                    // 残差块地址：token 行起点 + h0 个元素；mls.st 的段距为通道间距（字节）。
                    %rf_roff = arith.addi %r0, %rf_h0 : index
                    %rf_roff64 = arith.index_cast %rf_roff : index to i64
                    %rf_rp = llvm.getelementptr %res_ptr[%rf_roff64] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                    // 模拟器从目的 tile 寄存器读取类型：跨类型的操作先配置目的 seed。
                    %rf_ub = llvm.mlir.undef : !tilebf
                    %rf_cfgb = ame.msettyp %rf_ub, %desc_bf : (!tilebf, i64) -> !tilebf
                    %rf_xb = ame.mls.st %rf_cfgb, %rf_rp, %rf_stride64 : (!tilebf, !llvm.ptr, i64) -> !tilebf
                    %rf_uf = llvm.mlir.undef : !tile
                    %rf_cfgf = ame.msettyp %rf_uf, %desc : (!tile, i64) -> !tile
                    %rf_xf = ame.mconv.ew %rf_cfgf, %rf_xb : (!tile, !tilebf) -> !tile
                    %rf_up = llvm.mlir.undef : !tile
                    %rf_cfgp = ame.msettyp %rf_up, %desc : (!tile, i64) -> !tile
                    %rf_pf = ame.mls.rm %rf_cfgp, %ptp : (!tile, !llvm.ptr) -> !tile
                    %rf_um = llvm.mlir.undef : !tile
                    %rf_prod = ame.mmul.ew %rf_um, %rf_xf, %rf_pf : (!tile, !tile, !tile) -> !tile
                    %rf_u0 = llvm.mlir.undef : !tile
                    %rf_prod0 = ame.madd.ew %rf_u0, %rf_zt, %rf_prod : (!tile, !tile, !tile) -> !tile
                    %rf_ur = llvm.mlir.undef : !tile
                    %rf_red = ame.mreduceadd.col %rf_ur, %rf_prod0 : (!tile, !tile) -> !tile
                    %rf_uo = llvm.mlir.undef : !tilebf
                    %rf_cfgo = ame.msettyp %rf_uo, %desc_bf : (!tilebf, i64) -> !tilebf
                    %rf_out = ame.mconv.ew %rf_cfgo, %rf_red : (!tilebf, !tile) -> !tilebf
                    ame.mss.rm %rf_out, %obtp : (!tilebf, !llvm.ptr) -> ()
                    // 结果 tile 的四行相同；只把第 0 行的 4 个 BF16 写到 layer[tok][h0 .. h0+3]。
                    scf.for %rf_u = %c0 to %c4 step %c1 {
                      %rf_u64 = arith.index_cast %rf_u : index to i64
                      %rf_sp = llvm.getelementptr %obtp[%rf_u64] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                      %rf_sv = llvm.load %rf_sp : !llvm.ptr -> i16
                      %rf_lh = arith.addi %rf_h0, %rf_u : index
                      %rf_lidx = arith.addi %l0, %rf_lh : index
                      %rf_lidx64 = arith.index_cast %rf_lidx : index to i64
                      %rf_lp = llvm.getelementptr %layer_ptr[%rf_lidx64] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                      llvm.store %rf_sv, %rf_lp : i16, !llvm.ptr
                    }
                  }
                  // 015: 标量循环的五个指针输入前进到 tile 未覆盖的位置；循环体本身未改，处理余下的 H % 4 个元素。
                  %rf_fr0 = arith.addi %r0, %rf_full : index
                  %rf_fr1 = arith.addi %r1, %rf_full : index
                  %rf_fr2 = arith.addi %r2, %rf_full : index
                  %rf_fr3 = arith.addi %r3, %rf_full : index
                  %rf_fl0 = arith.addi %l0, %rf_full : index
                  %rf_fr0i = arith.index_cast %rf_fr0 : index to i64
                  %rf_fr1i = arith.index_cast %rf_fr1 : index to i64
                  %rf_fr2i = arith.index_cast %rf_fr2 : index to i64
                  %rf_fr3i = arith.index_cast %rf_fr3 : index to i64
                  %rf_fl0i = arith.index_cast %rf_fl0 : index to i64
                  %rf_fr0p = llvm.getelementptr %res_ptr[%rf_fr0i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                  %rf_fr1p = llvm.getelementptr %res_ptr[%rf_fr1i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                  %rf_fr2p = llvm.getelementptr %res_ptr[%rf_fr2i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                  %rf_fr3p = llvm.getelementptr %res_ptr[%rf_fr3i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                  %rf_fl0p = llvm.getelementptr %layer_ptr[%rf_fl0i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                  // Keep the RV64 hot loop on four-byte fetch boundaries.
                  // Tied early-clobber operands hold the advancing row pointers.
                  // Keep the original pair and scalar-tail loops in the main section.
                  // Wide rows may jump to an aligned packed-load block after the scalar tail,
                  // which preserves the additional scratch registers it uses.
                  // Per-column FP32 operation order and BF16 rounding are unchanged.
                  %row_end = llvm.inline_asm has_side_effects ".option push\n.option norvc\n.p2align 2\nbeq $4, $10, 4f\nlui t0, 8\naddi t0, t0, -1\nfmv.w.x ft3, zero\nsub t5, $10, $4\nandi t5, t5, 2\nsub t5, $10, t5\nbeq $4, t5, 7f\nsub t4, t5, $4\nsltiu t4, t4, 256\nbnez t4, 1f\nj 8f\n1:\nlh t2, 0($0)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nlh t2, 0($1)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nlh t2, 0($2)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nlh t2, 0($3)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\n6:\nsh t4, 0($4)\nlh t2, 2($0)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nlh t2, 2($1)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nlh t2, 2($2)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nlh t2, 2($3)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\n9:\nsh t4, 2($4)\naddi $0, $0, 4\naddi $1, $1, 4\naddi $2, $2, 4\naddi $3, $3, 4\naddi $4, $4, 4\nbne $4, t5, 1b\n7:\nbeq $4, $10, 4f\nlh t2, 0($0)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nlh t2, 0($1)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nlh t2, 0($2)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nlh t2, 0($3)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\n3:\nsh t4, 0($4)\nj 4f\n8:\nor t4, $0, $1\nor t4, t4, $2\nor t4, t4, $3\nandi t4, t4, 3\nbeqz t4, 9f\nj 1b\n9:\naddi sp, sp, -16\nsd t1, 0(sp)\nfsd ft2, 8(sp)\nlui t1, 0xffff0\nsub t4, t5, $4\nandi t4, t4, 4\nsub t5, t5, t4\n10:\nlw t2, 0($0)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft2, ft3, ft0\nlw t2, 0($1)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft2, ft2, ft0\nlw t2, 0($2)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft2, ft2, ft0\nlw t2, 0($3)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft2, ft2, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\nsh t4, 0($4)\nfmv.x.w t2, ft2\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\nsh t4, 2($4)\nlw t2, 4($0)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft2, ft3, ft0\nlw t2, 4($1)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft2, ft2, ft0\nlw t2, 4($2)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft2, ft2, ft0\nlw t2, 4($3)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft2, ft2, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\nsh t4, 4($4)\nfmv.x.w t2, ft2\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\nsh t4, 6($4)\naddi $0, $0, 8\naddi $1, $1, 8\naddi $2, $2, 8\naddi $3, $3, 8\naddi $4, $4, 8\nbne $4, t5, 10b\nfld ft2, 8(sp)\nld t1, 0(sp)\naddi sp, sp, 16\nsub t5, $10, $4\nandi t5, t5, 2\nsub t5, $10, t5\nbne $4, t5, 1b\nj 7b\n4:\n.option pop", "=&r,=&r,=&r,=&r,=&r,0,1,2,3,4,r,f,f,f,f,~{t0},~{t2},~{t4},~{t5},~{ft0},~{ft1},~{ft3},~{memory}" %rf_fr0p, %rf_fr1p, %rf_fr2p, %rf_fr3p, %rf_fl0p, %lep, %p0, %p1, %p2, %p3 : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, f32, f32, f32, f32) -> !llvm.struct<(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)>
                } else {
                  // 013 的五个指针输入：从行首起步，覆盖整行。
                  %rf_nr0i = arith.index_cast %r0 : index to i64
                  %rf_nr1i = arith.index_cast %r1 : index to i64
                  %rf_nr2i = arith.index_cast %r2 : index to i64
                  %rf_nr3i = arith.index_cast %r3 : index to i64
                  %rf_nl0i = arith.index_cast %l0 : index to i64
                  %rf_nr0p = llvm.getelementptr %res_ptr[%rf_nr0i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                  %rf_nr1p = llvm.getelementptr %res_ptr[%rf_nr1i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                  %rf_nr2p = llvm.getelementptr %res_ptr[%rf_nr2i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                  %rf_nr3p = llvm.getelementptr %res_ptr[%rf_nr3i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                  %rf_nl0p = llvm.getelementptr %layer_ptr[%rf_nl0i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                %row_end = llvm.inline_asm has_side_effects ".option push\n.option norvc\n.p2align 2\nbeq $4, $10, 4f\nlui t0, 8\naddi t0, t0, -1\nfmv.w.x ft3, zero\nsub t5, $10, $4\nandi t5, t5, 2\nsub t5, $10, t5\nbeq $4, t5, 7f\nsub t4, t5, $4\nsltiu t4, t4, 256\nbnez t4, 1f\nj 8f\n1:\nlh t2, 0($0)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nlh t2, 0($1)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nlh t2, 0($2)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nlh t2, 0($3)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\n6:\nsh t4, 0($4)\nlh t2, 2($0)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nlh t2, 2($1)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nlh t2, 2($2)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nlh t2, 2($3)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\n9:\nsh t4, 2($4)\naddi $0, $0, 4\naddi $1, $1, 4\naddi $2, $2, 4\naddi $3, $3, 4\naddi $4, $4, 4\nbne $4, t5, 1b\n7:\nbeq $4, $10, 4f\nlh t2, 0($0)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nlh t2, 0($1)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nlh t2, 0($2)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nlh t2, 0($3)\nslli t2, t2, 16\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\n3:\nsh t4, 0($4)\nj 4f\n8:\nor t4, $0, $1\nor t4, t4, $2\nor t4, t4, $3\nandi t4, t4, 3\nbeqz t4, 9f\nj 1b\n9:\naddi sp, sp, -16\nsd t1, 0(sp)\nfsd ft2, 8(sp)\nlui t1, 0xffff0\nsub t4, t5, $4\nandi t4, t4, 4\nsub t5, t5, t4\n10:\nlw t2, 0($0)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft2, ft3, ft0\nlw t2, 0($1)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft2, ft2, ft0\nlw t2, 0($2)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft2, ft2, ft0\nlw t2, 0($3)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft2, ft2, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\nsh t4, 0($4)\nfmv.x.w t2, ft2\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\nsh t4, 2($4)\nlw t2, 4($0)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $11\nfadd.s ft1, ft3, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $11\nfadd.s ft2, ft3, ft0\nlw t2, 4($1)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $12\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $12\nfadd.s ft2, ft2, ft0\nlw t2, 4($2)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $13\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $13\nfadd.s ft2, ft2, ft0\nlw t2, 4($3)\nslliw t4, t2, 16\nand t2, t2, t1\nfmv.w.x ft0, t4\nfmul.s ft0, ft0, $14\nfadd.s ft1, ft1, ft0\nfmv.w.x ft0, t2\nfmul.s ft0, ft0, $14\nfadd.s ft2, ft2, ft0\nfmv.x.w t2, ft1\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\nsh t4, 4($4)\nfmv.x.w t2, ft2\nsrliw t4, t2, 16\nandi t4, t4, 1\nadd t2, t2, t0\nadd t2, t2, t4\nsrliw t4, t2, 16\nsh t4, 6($4)\naddi $0, $0, 8\naddi $1, $1, 8\naddi $2, $2, 8\naddi $3, $3, 8\naddi $4, $4, 8\nbne $4, t5, 10b\nfld ft2, 8(sp)\nld t1, 0(sp)\naddi sp, sp, 16\nsub t5, $10, $4\nandi t5, t5, 2\nsub t5, $10, t5\nbne $4, t5, 1b\nj 7b\n4:\n.option pop", "=&r,=&r,=&r,=&r,=&r,0,1,2,3,4,r,f,f,f,f,~{t0},~{t2},~{t4},~{t5},~{ft0},~{ft1},~{ft3},~{memory}" %rf_nr0p, %rf_nr1p, %rf_nr2p, %rf_nr3p, %rf_nl0p, %lep, %p0, %p1, %p2, %p3 : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, f32, f32, f32, f32) -> !llvm.struct<(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)>
                }
              }
            } else {
              %ps_u1 = llvm.mlir.undef : !tile
              %ps_cfg1 = ame.msettyp %ps_u1, %desc : (!tile, i64) -> !tile
              %ps_neg_lg = ame.mls.rm %ps_cfg1, %nlp : (!tile, !llvm.ptr) -> !tile
              %ps_arg = ame.mmul.ew %affine, %affine, %ps_neg_lg : (!tile, !tile, !tile) -> !tile
              %ps_exp = ame.mexp2.ew %ps_arg, %ps_arg : (!tile, !tile) -> !tile
              %ps_u2 = llvm.mlir.undef : !tile
              %ps_cfg2 = ame.msettyp %ps_u2, %desc : (!tile, i64) -> !tile
              %ps_ones = ame.mls.rm %ps_cfg2, %onp : (!tile, !llvm.ptr) -> !tile
              %ps_den = ame.madd.ew %ps_exp, %ps_exp, %ps_ones : (!tile, !tile, !tile) -> !tile
              %ps_sig = ame.mrec.ew %ps_den, %ps_den : (!tile, !tile) -> !tile
              // tile 存回栈，再按有效行乘 2 写到 post。
              ame.mss.rm %ps_sig, %cp : (!tile, !llvm.ptr) -> ()
              scf.for %r = %c0 to %valid step %c1 {
                %tok = arith.addi %t0, %r : index
                scf.for %c = %c0 to %c4 step %c1 {
                  %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                  %qv = arith.mulf %v, %two : f32
                  memref.store %qv, %post[%tok, %c] : memref<?x4xf32>
                }
              }
            }
          }
        }
      }
      ame.release : () -> ()
      scf.yield %i0 : i32
    } else {
      scf.yield %i1 : i32
    }
    return %status : i32
  }
}
