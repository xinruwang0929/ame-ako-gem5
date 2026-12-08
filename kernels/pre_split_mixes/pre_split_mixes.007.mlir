// 007: parent 006.
// 尾块处理。006 里最后不足 4 行的 r 行（r = 1、2、3）走标量暂存路径，一次调用约 1900 周期。
// N >= 4 时这 r 行可以并进一个落在有效范围内的 4 行窗口 [N-4, N)：
//   窗口与最后一个满块重叠 4-r 行，重叠的行重算后写出相同的值，不读写任何矩阵有效范围之外的地址。
//   窗口不能取代第 k 个满块（k = 1 时会漏掉前 r 行），所以是 k 个满块加一个窗口。
//   窗口起点是行号 N-4，偏移用行步长：x 96、comb 64、pre/post 16 字节。窗口的代价与一个满块相同。
// N < 4 时没有这样的窗口，保留 006 的标量暂存路径（起点 0、有效行 N）。
// 继承自 006：块在外、六个列组在块内展开，类型种子与地址经 iter_args 递推，bias tile 驻留矩阵寄存器，
// scale 与常量用标量操作数。运算与 001 相同。
!tile = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>

module {
  // 三个输入依次是 input_mixes、mhc_scale、mhc_base，三个输出对应 TileLang 的三组 mix。
  // 动态首维是 token 数 N。LLVM 转换根据属性生成 C 包装，i32 用于将获取 AME 的状态传给驱动。
  func.func @pre_split_mixes(
      %x: memref<?x24xf32>, %scales: memref<3xf32>, %bias: memref<24xf32>,
      %pre: memref<?x4xf32>, %post: memref<?x4xf32>,
      %comb: memref<?x16xf32>) -> i32 attributes {llvm.emit_c_interface} {
    // 索引常量：循环边界和每组 4 列。
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    // i64 字节偏移常量：一个 float 4 字节。x 每行 96 字节、comb 每行 64 字节、pre/post 每行 16 字节；
    // 每块 4 行，所以块步长分别是 384、256、64 字节。
    %off256 = arith.constant 256 : i64
    %off384 = arith.constant 384 : i64
    %off16 = arith.constant 16 : i64
    %off32 = arith.constant 32 : i64
    %off48 = arith.constant 48 : i64
    %off64 = arith.constant 64 : i64
    %off80 = arith.constant 80 : i64
    %off96 = arith.constant 96 : i64
    // i64 常量：AME 所有权位、跨步访存的字节步长。
    %zero64 = arith.constant 0 : i64
    %one64 = arith.constant 1 : i64
    %stride0 = arith.constant 0 : i64
    // 浮点常量分别用于尾块填零、sigmoid 的换底系数与 1、post 的系数 2、pre 的 epsilon。
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %f2 = arith.constant 2.0 : f32
    %eps = arith.constant 1.0e-6 : f32
    // −log2(e) 的 FP32 舍入值， sigmoid 的指数换底系数。
    %flog = arith.constant -1.4426950408889634 : f32
    // 这些常量的位模式，供标量操作数形式的 AME 指令使用。
    %twobits = arith.bitcast %f2 : f32 to i32
    %epsbits = arith.bitcast %eps : f32 to i32
    %flogbits = arith.bitcast %flog : f32 to i32
    %onebits = arith.bitcast %f1 : f32 to i32
    // 返回给 C 驱动的 i32 状态。
    %ok = arith.constant 0 : i32
    %fail = arith.constant 1 : i32
    // FP32, round-to-nearest-even descriptor, ZTT_DTYPE_FP32_RNE.
    %desc = arith.constant 540016928 : i64
    // 从输入 memref 的第 0 维读取运行时 token 数。
    %n = memref.dim %x, %c0 : memref<?x24xf32>

    // 两块 64 字节对齐的栈暂存区：尾块标量路径的输入和结果。
    %a = memref.alloca() alignment = 64 : memref<4x4xf32>
    %out = memref.alloca() alignment = 64 : memref<4x4xf32>
    %ai = memref.extract_aligned_pointer_as_index %a : memref<4x4xf32> -> index
    %oi = memref.extract_aligned_pointer_as_index %out : memref<4x4xf32> -> index
    // 输入和输出矩阵的首元素地址。驱动传入的 memref 偏移为 0，行主序，步长就是列数。
    %xi = memref.extract_aligned_pointer_as_index %x : memref<?x24xf32> -> index
    %prei = memref.extract_aligned_pointer_as_index %pre : memref<?x4xf32> -> index
    %posti = memref.extract_aligned_pointer_as_index %post : memref<?x4xf32> -> index
    %combi = memref.extract_aligned_pointer_as_index %comb : memref<?x16xf32> -> index
    %biasi = memref.extract_aligned_pointer_as_index %bias : memref<24xf32> -> index
    %a64 = arith.index_cast %ai : index to i64
    %o64 = arith.index_cast %oi : index to i64
    %x64 = arith.index_cast %xi : index to i64
    %pre64 = arith.index_cast %prei : index to i64
    %post64 = arith.index_cast %posti : index to i64
    %comb64 = arith.index_cast %combi : index to i64
    %bias64 = arith.index_cast %biasi : index to i64
    %ap = llvm.inttoptr %a64 : i64 to !llvm.ptr
    %op = llvm.inttoptr %o64 : i64 to !llvm.ptr

    // 请求 AME 所有权，用返回值的最低位判断是否可以进入计算。
    %owner = ame.acquire %zero64 : (i64) -> i64
    %bit = arith.andi %owner, %one64 : i64
    %owned = arith.cmpi ne, %bit, %zero64 : i64
    %status = scf.if %owned -> (i32) {
      // 写 ametype CSR：标量操作数按 FP32、舍入到最近偶数解释。inline asm 必须带副作用标记，
      // 否则没有结果的调用会被当作死代码删除。
      llvm.inline_asm has_side_effects "csrw 0xcc2, $0", "r,~{dirflag},~{fpsr},~{flags}" %desc : (i64) -> ()

      // 六个列组的 bias tile。mls.st 以步长 0 从本组的 4 个 bias 值连取 4 段 16 字节，四行相同。
      // 每个 tile 用一个只使用一次的类型种子装载。
      %bp0 = llvm.inttoptr %bias64 : i64 to !llvm.ptr
      %seed0 = llvm.mlir.undef : !tile
      %cfg0 = ame.msettyp %seed0, %desc : (!tile, i64) -> !tile
      %bt0 = ame.mls.st %cfg0, %bp0, %stride0 : (!tile, !llvm.ptr, i64) -> !tile
      %bias16 = arith.addi %bias64, %off16 : i64
      %bp1 = llvm.inttoptr %bias16 : i64 to !llvm.ptr
      %seed1 = llvm.mlir.undef : !tile
      %cfg1 = ame.msettyp %seed1, %desc : (!tile, i64) -> !tile
      %bt1 = ame.mls.st %cfg1, %bp1, %stride0 : (!tile, !llvm.ptr, i64) -> !tile
      %bias32 = arith.addi %bias64, %off32 : i64
      %bp2 = llvm.inttoptr %bias32 : i64 to !llvm.ptr
      %seed2 = llvm.mlir.undef : !tile
      %cfg2 = ame.msettyp %seed2, %desc : (!tile, i64) -> !tile
      %bt2 = ame.mls.st %cfg2, %bp2, %stride0 : (!tile, !llvm.ptr, i64) -> !tile
      %bias48 = arith.addi %bias64, %off48 : i64
      %bp3 = llvm.inttoptr %bias48 : i64 to !llvm.ptr
      %seed3 = llvm.mlir.undef : !tile
      %cfg3 = ame.msettyp %seed3, %desc : (!tile, i64) -> !tile
      %bt3 = ame.mls.st %cfg3, %bp3, %stride0 : (!tile, !llvm.ptr, i64) -> !tile
      %bias64c = arith.addi %bias64, %off64 : i64
      %bp4 = llvm.inttoptr %bias64c : i64 to !llvm.ptr
      %seed4 = llvm.mlir.undef : !tile
      %cfg4 = ame.msettyp %seed4, %desc : (!tile, i64) -> !tile
      %bt4 = ame.mls.st %cfg4, %bp4, %stride0 : (!tile, !llvm.ptr, i64) -> !tile
      %bias80 = arith.addi %bias64, %off80 : i64
      %bp5 = llvm.inttoptr %bias80 : i64 to !llvm.ptr
      %seed5 = llvm.mlir.undef : !tile
      %cfg5 = ame.msettyp %seed5, %desc : (!tile, i64) -> !tile
      %bt5 = ame.mls.st %cfg5, %bp5, %stride0 : (!tile, !llvm.ptr, i64) -> !tile

      // scale 直接以 mhc_scale 的值作标量乘数：pre、post、comb（四组共用）。
      %s0 = memref.load %scales[%c0] : memref<3xf32>
      %s1 = memref.load %scales[%c1] : memref<3xf32>
      %s2 = memref.load %scales[%c2] : memref<3xf32>
      %s0b = arith.bitcast %s0 : f32 to i32
      %s1b = arith.bitcast %s1 : f32 to i32
      %s2b = arith.bitcast %s2 : f32 to i32

      // 满块循环：N/4 个块，每块 4 个 token。类型种子、x/comb/pre/post 的当前字节地址在迭代间递推。
      // 块内六个列组依次展开，每一步都用上一步的结果作类型种子，块内没有 msettyp。
      %k = arith.divui %n, %c4 : index
      // 初值种子：单独 msettyp 一次，不占用任何 bias tile。
      %seedx = llvm.mlir.undef : !tile
      %cfgx = ame.msettyp %seedx, %desc : (!tile, i64) -> !tile
      // 循环结果 %loop#0 是最后一块的 tile，作为尾部窗口的类型种子。
      %loop:5 = scf.for %i = %c0 to %k step %c1 iter_args(
          %seed = %cfgx, %xcur = %x64, %ccur = %comb64, %pcur = %pre64, %qcur = %post64)
          -> (!tile, i64, i64, i64, i64) {
        %xp = llvm.inttoptr %xcur : i64 to !llvm.ptr
        %cp = llvm.inttoptr %ccur : i64 to !llvm.ptr
        %pp = llvm.inttoptr %pcur : i64 to !llvm.ptr
        %qp = llvm.inttoptr %qcur : i64 to !llvm.ptr
        // 第 0 组：pre。z = x × s0 + b，sigmoid 在 tile 上计算，再 + epsilon。
        %p0 = ame.mls.st %seed, %xp, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %p1 = ame.mmul.ew.x %p0, %s0b, %p0 : (!tile, i32, !tile) -> !tile
        %p2 = ame.madd.ew %p1, %p1, %bt0 : (!tile, !tile, !tile) -> !tile
        %p3 = ame.mmul.ew.x %p2, %flogbits, %p2 : (!tile, i32, !tile) -> !tile
        %p4 = ame.mexp2.ew %p3, %p3 : (!tile, !tile) -> !tile
        %p5 = ame.madd.ew.x %p4, %onebits, %p4 : (!tile, i32, !tile) -> !tile
        %p6 = ame.mrec.ew %p5, %p5 : (!tile, !tile) -> !tile
        %p7 = ame.madd.ew.x %p6, %epsbits, %p6 : (!tile, i32, !tile) -> !tile
        ame.mss.rm %p7, %pp : (!tile, !llvm.ptr) -> ()
        // 第 1 组：post。同上，收尾改为 × 2。
        %xcur16 = arith.addi %xcur, %off16 : i64
        %xp16 = llvm.inttoptr %xcur16 : i64 to !llvm.ptr
        %q0 = ame.mls.st %p7, %xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %q1 = ame.mmul.ew.x %q0, %s1b, %q0 : (!tile, i32, !tile) -> !tile
        %q2 = ame.madd.ew %q1, %q1, %bt1 : (!tile, !tile, !tile) -> !tile
        %q3 = ame.mmul.ew.x %q2, %flogbits, %q2 : (!tile, i32, !tile) -> !tile
        %q4 = ame.mexp2.ew %q3, %q3 : (!tile, !tile) -> !tile
        %q5 = ame.madd.ew.x %q4, %onebits, %q4 : (!tile, i32, !tile) -> !tile
        %q6 = ame.mrec.ew %q5, %q5 : (!tile, !tile) -> !tile
        %q7 = ame.mmul.ew.x %q6, %twobits, %q6 : (!tile, i32, !tile) -> !tile
        ame.mss.rm %q7, %qp : (!tile, !llvm.ptr) -> ()
        // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
        %xcur32 = arith.addi %xcur, %off32 : i64
        %xp32 = llvm.inttoptr %xcur32 : i64 to !llvm.ptr
        %r0 = ame.mls.st %q7, %xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %r1 = ame.mmul.ew.x %r0, %s2b, %r0 : (!tile, i32, !tile) -> !tile
        %r2 = ame.madd.ew %r1, %r1, %bt2 : (!tile, !tile, !tile) -> !tile
        ame.mss.st %r2, %cp, %off64 : (!tile, !llvm.ptr, i64) -> ()
        %xcur48 = arith.addi %xcur, %off48 : i64
        %xp48 = llvm.inttoptr %xcur48 : i64 to !llvm.ptr
        %ccur16 = arith.addi %ccur, %off16 : i64
        %cp16 = llvm.inttoptr %ccur16 : i64 to !llvm.ptr
        %t0 = ame.mls.st %r2, %xp48, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %t1 = ame.mmul.ew.x %t0, %s2b, %t0 : (!tile, i32, !tile) -> !tile
        %t2 = ame.madd.ew %t1, %t1, %bt3 : (!tile, !tile, !tile) -> !tile
        ame.mss.st %t2, %cp16, %off64 : (!tile, !llvm.ptr, i64) -> ()
        %xcur64 = arith.addi %xcur, %off64 : i64
        %xp64 = llvm.inttoptr %xcur64 : i64 to !llvm.ptr
        %ccur32 = arith.addi %ccur, %off32 : i64
        %cp32 = llvm.inttoptr %ccur32 : i64 to !llvm.ptr
        %u0 = ame.mls.st %t2, %xp64, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %u1 = ame.mmul.ew.x %u0, %s2b, %u0 : (!tile, i32, !tile) -> !tile
        %u2 = ame.madd.ew %u1, %u1, %bt4 : (!tile, !tile, !tile) -> !tile
        ame.mss.st %u2, %cp32, %off64 : (!tile, !llvm.ptr, i64) -> ()
        %xcur80 = arith.addi %xcur, %off80 : i64
        %xp80 = llvm.inttoptr %xcur80 : i64 to !llvm.ptr
        %ccur48 = arith.addi %ccur, %off48 : i64
        %cp48 = llvm.inttoptr %ccur48 : i64 to !llvm.ptr
        %v0 = ame.mls.st %u2, %xp80, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %v1 = ame.mmul.ew.x %v0, %s2b, %v0 : (!tile, i32, !tile) -> !tile
        %v2 = ame.madd.ew %v1, %v1, %bt5 : (!tile, !tile, !tile) -> !tile
        ame.mss.st %v2, %cp48, %off64 : (!tile, !llvm.ptr, i64) -> ()
        // 推进到下一块。
        %xnext = arith.addi %xcur, %off384 : i64
        %cnext = arith.addi %ccur, %off256 : i64
        %pnext = arith.addi %pcur, %off64 : i64
        %qnext = arith.addi %qcur, %off64 : i64
        scf.yield %v2, %xnext, %cnext, %pnext, %qnext : !tile, i64, i64, i64, i64
      }
      // 尾部：N = 4k + r。
      %rem = arith.remsi %n, %c4 : index
      %has_tail = arith.cmpi ne, %rem, %c0 : index
      scf.if %has_tail {
        %ge4 = arith.cmpi uge, %n, %c4 : index
        scf.if %ge4 {
          // N >= 4：一个落在有效范围内的窗口 [N-4, N)，按满块的方式处理这 4 行。
          %last = arith.subi %n, %c4 : index
          %last64 = arith.index_cast %last : index to i64
          %xlast = arith.muli %last64, %off96 : i64
          %exl = arith.addi %x64, %xlast : i64
          %clast = arith.muli %last64, %off64 : i64
          %ecl = arith.addi %comb64, %clast : i64
          %plast = arith.muli %last64, %off16 : i64
          %epl = arith.addi %pre64, %plast : i64
          %eql = arith.addi %post64, %plast : i64
            %e_xp = llvm.inttoptr %exl : i64 to !llvm.ptr
            %e_cp = llvm.inttoptr %ecl : i64 to !llvm.ptr
            %e_pp = llvm.inttoptr %epl : i64 to !llvm.ptr
            %e_qp = llvm.inttoptr %eql : i64 to !llvm.ptr
            // 第 0 组：pre。z = x × s0 + b，sigmoid 在 tile 上计算，再 + epsilon。
            %e_p0 = ame.mls.st %loop#0, %e_xp, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_p1 = ame.mmul.ew.x %e_p0, %s0b, %e_p0 : (!tile, i32, !tile) -> !tile
            %e_p2 = ame.madd.ew %e_p1, %e_p1, %bt0 : (!tile, !tile, !tile) -> !tile
            %e_p3 = ame.mmul.ew.x %e_p2, %flogbits, %e_p2 : (!tile, i32, !tile) -> !tile
            %e_p4 = ame.mexp2.ew %e_p3, %e_p3 : (!tile, !tile) -> !tile
            %e_p5 = ame.madd.ew.x %e_p4, %onebits, %e_p4 : (!tile, i32, !tile) -> !tile
            %e_p6 = ame.mrec.ew %e_p5, %e_p5 : (!tile, !tile) -> !tile
            %e_p7 = ame.madd.ew.x %e_p6, %epsbits, %e_p6 : (!tile, i32, !tile) -> !tile
            ame.mss.rm %e_p7, %e_pp : (!tile, !llvm.ptr) -> ()
            // 第 1 组：post。同上，收尾改为 × 2。
            %e_xcur16 = arith.addi %exl, %off16 : i64
            %e_xp16 = llvm.inttoptr %e_xcur16 : i64 to !llvm.ptr
            %e_q0 = ame.mls.st %e_p7, %e_xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_q1 = ame.mmul.ew.x %e_q0, %s1b, %e_q0 : (!tile, i32, !tile) -> !tile
            %e_q2 = ame.madd.ew %e_q1, %e_q1, %bt1 : (!tile, !tile, !tile) -> !tile
            %e_q3 = ame.mmul.ew.x %e_q2, %flogbits, %e_q2 : (!tile, i32, !tile) -> !tile
            %e_q4 = ame.mexp2.ew %e_q3, %e_q3 : (!tile, !tile) -> !tile
            %e_q5 = ame.madd.ew.x %e_q4, %onebits, %e_q4 : (!tile, i32, !tile) -> !tile
            %e_q6 = ame.mrec.ew %e_q5, %e_q5 : (!tile, !tile) -> !tile
            %e_q7 = ame.mmul.ew.x %e_q6, %twobits, %e_q6 : (!tile, i32, !tile) -> !tile
            ame.mss.rm %e_q7, %e_qp : (!tile, !llvm.ptr) -> ()
            // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
            %e_xcur32 = arith.addi %exl, %off32 : i64
            %e_xp32 = llvm.inttoptr %e_xcur32 : i64 to !llvm.ptr
            %e_r0 = ame.mls.st %e_q7, %e_xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_r1 = ame.mmul.ew.x %e_r0, %s2b, %e_r0 : (!tile, i32, !tile) -> !tile
            %e_r2 = ame.madd.ew %e_r1, %e_r1, %bt2 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %e_r2, %e_cp, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %e_xcur48 = arith.addi %exl, %off48 : i64
            %e_xp48 = llvm.inttoptr %e_xcur48 : i64 to !llvm.ptr
            %e_ccur16 = arith.addi %ecl, %off16 : i64
            %e_cp16 = llvm.inttoptr %e_ccur16 : i64 to !llvm.ptr
            %e_t0 = ame.mls.st %e_r2, %e_xp48, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_t1 = ame.mmul.ew.x %e_t0, %s2b, %e_t0 : (!tile, i32, !tile) -> !tile
            %e_t2 = ame.madd.ew %e_t1, %e_t1, %bt3 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %e_t2, %e_cp16, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %e_xcur64 = arith.addi %exl, %off64 : i64
            %e_xp64 = llvm.inttoptr %e_xcur64 : i64 to !llvm.ptr
            %e_ccur32 = arith.addi %ecl, %off32 : i64
            %e_cp32 = llvm.inttoptr %e_ccur32 : i64 to !llvm.ptr
            %e_u0 = ame.mls.st %e_t2, %e_xp64, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_u1 = ame.mmul.ew.x %e_u0, %s2b, %e_u0 : (!tile, i32, !tile) -> !tile
            %e_u2 = ame.madd.ew %e_u1, %e_u1, %bt4 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %e_u2, %e_cp32, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %e_xcur80 = arith.addi %exl, %off80 : i64
            %e_xp80 = llvm.inttoptr %e_xcur80 : i64 to !llvm.ptr
            %e_ccur48 = arith.addi %ecl, %off48 : i64
            %e_cp48 = llvm.inttoptr %e_ccur48 : i64 to !llvm.ptr
            %e_v0 = ame.mls.st %e_u2, %e_xp80, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_v1 = ame.mmul.ew.x %e_v0, %s2b, %e_v0 : (!tile, i32, !tile) -> !tile
            %e_v2 = ame.madd.ew %e_v1, %e_v1, %bt5 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %e_v2, %e_cp48, %off64 : (!tile, !llvm.ptr, i64) -> ()
        } else {
          // N < 4：没有可用的 4 行窗口。标量路径：有效行读到暂存区，无效行填零，只回写有效行。
          // 组循环。每个组用一个新的类型种子，tile 值不跨控制流边界传递。
          scf.for %group = %c0 to %c6 step %c1 {
            %base = arith.muli %group, %c4 : index
            %scale_idx = arith.minui %group, %c2 : index
            %factor = memref.load %scales[%scale_idx] : memref<3xf32>
            %factorbits = arith.bitcast %factor : f32 to i32
            %bcol = arith.muli %base, %c4 : index
            %biasg = arith.addi %biasi, %bcol : index
            %biasg64 = arith.index_cast %biasg : index to i64
            %biasgp = llvm.inttoptr %biasg64 : i64 to !llvm.ptr
            %seed_b = llvm.mlir.undef : !tile
            %cfg_b = ame.msettyp %seed_b, %desc : (!tile, i64) -> !tile
            %b_tile = ame.mls.st %cfg_b, %biasgp, %stride0 : (!tile, !llvm.ptr, i64) -> !tile
            %sigmoid_group = arith.cmpi ult, %group, %c2 : index
            %is_pre = arith.cmpi eq, %group, %c0 : index
            %comb_group = arith.subi %group, %c2 : index
            %comb_base = arith.muli %comb_group, %c4 : index
            // 标量打包：有效行读取输入，无效行填零并跳过对输入的访问。
            scf.for %r = %c0 to %c4 step %c1 {
              %active = arith.cmpi ult, %r, %n : index
              scf.for %lane = %c0 to %c4 step %c1 {
                %col = arith.addi %base, %lane : index
                %xv = scf.if %active -> (f32) {
                    %v = memref.load %x[%r, %col] : memref<?x24xf32>
                  scf.yield %v : f32
                } else {
                  scf.yield %f0 : f32
                }
                memref.store %xv, %a[%r, %lane] : memref<4x4xf32>
              }
            }
            // AME 计算：msettyp 配置类型并装载输入，之后每一步用上一步的结果作类型种子。
            %seed_t = llvm.mlir.undef : !tile
            %cfg_t = ame.msettyp %seed_t, %desc : (!tile, i64) -> !tile
            %x_tile = ame.mls.rm %cfg_t, %ap : (!tile, !llvm.ptr) -> !tile
            %product = ame.mmul.ew.x %x_tile, %factorbits, %x_tile : (!tile, i32, !tile) -> !tile
            %z = ame.madd.ew %product, %product, %b_tile : (!tile, !tile, !tile) -> !tile
            scf.if %sigmoid_group {
              %t = ame.mmul.ew.x %z, %flogbits, %z : (!tile, i32, !tile) -> !tile
              %e = ame.mexp2.ew %t, %t : (!tile, !tile) -> !tile
              %d = ame.madd.ew.x %e, %onebits, %e : (!tile, i32, !tile) -> !tile
              %sg = ame.mrec.ew %d, %d : (!tile, !tile) -> !tile
              ame.mss.rm %sg, %op : (!tile, !llvm.ptr) -> ()
            } else {
              ame.mss.rm %z, %op : (!tile, !llvm.ptr) -> ()
            }
            // 只回写有效行。
            scf.for %r = %c0 to %n step %c1 {
                            scf.for %lane = %c0 to %c4 step %c1 {
                %v = memref.load %out[%r, %lane] : memref<4x4xf32>
                scf.if %sigmoid_group {
                  scf.if %is_pre {
                    // pre = sigmoid(z) + epsilon
                    %p = arith.addf %v, %eps : f32
                    memref.store %p, %pre[%r, %lane] : memref<?x4xf32>
                  } else {
                    // post = sigmoid(z) × 2
                    %q = arith.mulf %v, %f2 : f32
                    memref.store %q, %post[%r, %lane] : memref<?x4xf32>
                  }
                } else {
                  // comb 不经过 sigmoid。输出列为 (group - 2) × 4 + lane。
                  %col = arith.addi %comb_base, %lane : index
                  memref.store %v, %comb[%r, %col] : memref<?x16xf32>
                }
              }
            }
          }
        }
      }
      // 完成后释放 AME 并返回成功。
      ame.release : () -> ()
      scf.yield %ok : i32
    } else {
      scf.yield %fail : i32
    }
    return %status : i32
  }
}
