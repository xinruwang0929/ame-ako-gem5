// 008: parent 007.
// 热循环的指令布局。007 的满块循环每块 55 条指令、其中 51 条 4 字节，两类对齐位置上各有 29 条和 22 条，
// 所以无论内核入口对齐在哪一类，每块都要付 22 或 29 次额外取指；循环里还有 9 条指令是重复的标量扩展。
// 三处改动：
//   1. scale 和常量的位模式在循环外一次性零扩展成 i64。此前声明为 i32，指令操作数是 i64，
//      后端在循环内每次使用都重新生成 slli/srli。
//   2. 循环改用 scf.while，以 x 的当前地址与结束地址比较作为循环条件，不再维护计数器。
//      计数器的 addi 是循环里唯一的 2 字节指令，去掉后循环内所有指令都是 4 字节，
//      它们因此处在同一个对齐类别上：入口对齐时额外取指为 0，否则等于指令数。
//   3. 对齐审计：热循环首条指令在函数内的偏移取模 4，必要时在循环前放一条 2 字节 nop 把它调到 0。
//      内核入口 ≡ 0 (mod 4) 的 8 个用例（含全部大规模用例）因此不再付额外取指。
//      代价是每次调用一条 nop。
// 运算与 001 相同。继承自 007：块在外、六组展开、iter_args 递推、N ≥ 4 的尾行并入一个窗口、N < 4 走标量路径。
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
    // 先取 i32 位模式，再零扩展成 i64：AME 指令的标量操作数是 XLEN 宽，模拟器取其低 32 位。
    %twobits32 = arith.bitcast %f2 : f32 to i32
    %epsbits32 = arith.bitcast %eps : f32 to i32
    %flogbits32 = arith.bitcast %flog : f32 to i32
    %onebits32 = arith.bitcast %f1 : f32 to i32
    %twobits = arith.extui %twobits32 : i32 to i64
    %epsbits = arith.extui %epsbits32 : i32 to i64
    %flogbits = arith.extui %flogbits32 : i32 to i64
    %onebits = arith.extui %onebits32 : i32 to i64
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
      %s0b32 = arith.bitcast %s0 : f32 to i32
      %s1b32 = arith.bitcast %s1 : f32 to i32
      %s2b32 = arith.bitcast %s2 : f32 to i32
      %s0b = arith.extui %s0b32 : i32 to i64
      %s1b = arith.extui %s1b32 : i32 to i64
      %s2b = arith.extui %s2b32 : i32 to i64

      // 满块循环：N/4 个块，每块 4 个 token。类型种子、x/comb/pre/post 的当前字节地址在迭代间递推。
      // 块内六个列组依次展开，每一步都用上一步的结果作类型种子，块内没有 msettyp。
      // 循环内所有指令都是 4 字节指令，处在同一个对齐类别上。
      %k = arith.divui %n, %c4 : index
      %k64 = arith.index_cast %k : index to i64
      // 满块循环的结束地址：x 的起点加上 k 个块的跨度。
      %xspan = arith.muli %k64, %off384 : i64
      %xend = arith.addi %x64, %xspan : i64
      // 初值种子：单独 msettyp 一次，不占用任何 bias tile。
      %seedx = llvm.mlir.undef : !tile
      %cfgx = ame.msettyp %seedx, %desc : (!tile, i64) -> !tile
      // 循环结果 %loop#0 是最后一块的 tile，作为尾部窗口的类型种子。
      // 以 x 的当前地址是否到达结束地址作为循环条件，循环内没有计数器。
      // 对齐填充：2 字节 nop，使紧随其后的热循环首条指令落在函数内偏移 ≡ 0 (mod 4)。
      llvm.inline_asm has_side_effects "nop", "" : () -> ()
      %loop:5 = scf.while (%seed = %cfgx, %xcur = %x64, %ccur = %comb64, %pcur = %pre64, %qcur = %post64)
          : (!tile, i64, i64, i64, i64) -> (!tile, i64, i64, i64, i64) {
        %more = arith.cmpi ult, %xcur, %xend : i64
        scf.condition(%more) %seed, %xcur, %ccur, %pcur, %qcur : !tile, i64, i64, i64, i64
      } do {
      ^bb0(%seed: !tile, %xcur: i64, %ccur: i64, %pcur: i64, %qcur: i64):
        %xp = llvm.inttoptr %xcur : i64 to !llvm.ptr
        %cp = llvm.inttoptr %ccur : i64 to !llvm.ptr
        %pp = llvm.inttoptr %pcur : i64 to !llvm.ptr
        %qp = llvm.inttoptr %qcur : i64 to !llvm.ptr
        // 第 0 组：pre。z = x × s0 + b，sigmoid 在 tile 上计算，再 + epsilon。
        %p0 = ame.mls.st %seed, %xp, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %p1 = ame.mmul.ew.x %p0, %s0b, %p0 : (!tile, i64, !tile) -> !tile
        %p2 = ame.madd.ew %p1, %p1, %bt0 : (!tile, !tile, !tile) -> !tile
        %p3 = ame.mmul.ew.x %p2, %flogbits, %p2 : (!tile, i64, !tile) -> !tile
        %p4 = ame.mexp2.ew %p3, %p3 : (!tile, !tile) -> !tile
        %p5 = ame.madd.ew.x %p4, %onebits, %p4 : (!tile, i64, !tile) -> !tile
        %p6 = ame.mrec.ew %p5, %p5 : (!tile, !tile) -> !tile
        %p7 = ame.madd.ew.x %p6, %epsbits, %p6 : (!tile, i64, !tile) -> !tile
        ame.mss.rm %p7, %pp : (!tile, !llvm.ptr) -> ()
        // 第 1 组：post。同上，收尾改为 × 2。
        %xcur16 = arith.addi %xcur, %off16 : i64
        %xp16 = llvm.inttoptr %xcur16 : i64 to !llvm.ptr
        %q0 = ame.mls.st %p7, %xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %q1 = ame.mmul.ew.x %q0, %s1b, %q0 : (!tile, i64, !tile) -> !tile
        %q2 = ame.madd.ew %q1, %q1, %bt1 : (!tile, !tile, !tile) -> !tile
        %q3 = ame.mmul.ew.x %q2, %flogbits, %q2 : (!tile, i64, !tile) -> !tile
        %q4 = ame.mexp2.ew %q3, %q3 : (!tile, !tile) -> !tile
        %q5 = ame.madd.ew.x %q4, %onebits, %q4 : (!tile, i64, !tile) -> !tile
        %q6 = ame.mrec.ew %q5, %q5 : (!tile, !tile) -> !tile
        %q7 = ame.mmul.ew.x %q6, %twobits, %q6 : (!tile, i64, !tile) -> !tile
        ame.mss.rm %q7, %qp : (!tile, !llvm.ptr) -> ()
        // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
        %xcur32 = arith.addi %xcur, %off32 : i64
        %xp32 = llvm.inttoptr %xcur32 : i64 to !llvm.ptr
        %r0 = ame.mls.st %q7, %xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %r1 = ame.mmul.ew.x %r0, %s2b, %r0 : (!tile, i64, !tile) -> !tile
        %r2 = ame.madd.ew %r1, %r1, %bt2 : (!tile, !tile, !tile) -> !tile
        ame.mss.st %r2, %cp, %off64 : (!tile, !llvm.ptr, i64) -> ()
        %xcur48 = arith.addi %xcur, %off48 : i64
        %xp48 = llvm.inttoptr %xcur48 : i64 to !llvm.ptr
        %ccur16 = arith.addi %ccur, %off16 : i64
        %cp16 = llvm.inttoptr %ccur16 : i64 to !llvm.ptr
        %t0 = ame.mls.st %r2, %xp48, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %t1 = ame.mmul.ew.x %t0, %s2b, %t0 : (!tile, i64, !tile) -> !tile
        %t2 = ame.madd.ew %t1, %t1, %bt3 : (!tile, !tile, !tile) -> !tile
        ame.mss.st %t2, %cp16, %off64 : (!tile, !llvm.ptr, i64) -> ()
        %xcur64 = arith.addi %xcur, %off64 : i64
        %xp64 = llvm.inttoptr %xcur64 : i64 to !llvm.ptr
        %ccur32 = arith.addi %ccur, %off32 : i64
        %cp32 = llvm.inttoptr %ccur32 : i64 to !llvm.ptr
        %u0 = ame.mls.st %t2, %xp64, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %u1 = ame.mmul.ew.x %u0, %s2b, %u0 : (!tile, i64, !tile) -> !tile
        %u2 = ame.madd.ew %u1, %u1, %bt4 : (!tile, !tile, !tile) -> !tile
        ame.mss.st %u2, %cp32, %off64 : (!tile, !llvm.ptr, i64) -> ()
        %xcur80 = arith.addi %xcur, %off80 : i64
        %xp80 = llvm.inttoptr %xcur80 : i64 to !llvm.ptr
        %ccur48 = arith.addi %ccur, %off48 : i64
        %cp48 = llvm.inttoptr %ccur48 : i64 to !llvm.ptr
        %v0 = ame.mls.st %u2, %xp80, %off96 : (!tile, !llvm.ptr, i64) -> !tile
        %v1 = ame.mmul.ew.x %v0, %s2b, %v0 : (!tile, i64, !tile) -> !tile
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
            %e_p1 = ame.mmul.ew.x %e_p0, %s0b, %e_p0 : (!tile, i64, !tile) -> !tile
            %e_p2 = ame.madd.ew %e_p1, %e_p1, %bt0 : (!tile, !tile, !tile) -> !tile
            %e_p3 = ame.mmul.ew.x %e_p2, %flogbits, %e_p2 : (!tile, i64, !tile) -> !tile
            %e_p4 = ame.mexp2.ew %e_p3, %e_p3 : (!tile, !tile) -> !tile
            %e_p5 = ame.madd.ew.x %e_p4, %onebits, %e_p4 : (!tile, i64, !tile) -> !tile
            %e_p6 = ame.mrec.ew %e_p5, %e_p5 : (!tile, !tile) -> !tile
            %e_p7 = ame.madd.ew.x %e_p6, %epsbits, %e_p6 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %e_p7, %e_pp : (!tile, !llvm.ptr) -> ()
            // 第 1 组：post。同上，收尾改为 × 2。
            %e_xcur16 = arith.addi %exl, %off16 : i64
            %e_xp16 = llvm.inttoptr %e_xcur16 : i64 to !llvm.ptr
            %e_q0 = ame.mls.st %e_p7, %e_xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_q1 = ame.mmul.ew.x %e_q0, %s1b, %e_q0 : (!tile, i64, !tile) -> !tile
            %e_q2 = ame.madd.ew %e_q1, %e_q1, %bt1 : (!tile, !tile, !tile) -> !tile
            %e_q3 = ame.mmul.ew.x %e_q2, %flogbits, %e_q2 : (!tile, i64, !tile) -> !tile
            %e_q4 = ame.mexp2.ew %e_q3, %e_q3 : (!tile, !tile) -> !tile
            %e_q5 = ame.madd.ew.x %e_q4, %onebits, %e_q4 : (!tile, i64, !tile) -> !tile
            %e_q6 = ame.mrec.ew %e_q5, %e_q5 : (!tile, !tile) -> !tile
            %e_q7 = ame.mmul.ew.x %e_q6, %twobits, %e_q6 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %e_q7, %e_qp : (!tile, !llvm.ptr) -> ()
            // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
            %e_xcur32 = arith.addi %exl, %off32 : i64
            %e_xp32 = llvm.inttoptr %e_xcur32 : i64 to !llvm.ptr
            %e_r0 = ame.mls.st %e_q7, %e_xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_r1 = ame.mmul.ew.x %e_r0, %s2b, %e_r0 : (!tile, i64, !tile) -> !tile
            %e_r2 = ame.madd.ew %e_r1, %e_r1, %bt2 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %e_r2, %e_cp, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %e_xcur48 = arith.addi %exl, %off48 : i64
            %e_xp48 = llvm.inttoptr %e_xcur48 : i64 to !llvm.ptr
            %e_ccur16 = arith.addi %ecl, %off16 : i64
            %e_cp16 = llvm.inttoptr %e_ccur16 : i64 to !llvm.ptr
            %e_t0 = ame.mls.st %e_r2, %e_xp48, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_t1 = ame.mmul.ew.x %e_t0, %s2b, %e_t0 : (!tile, i64, !tile) -> !tile
            %e_t2 = ame.madd.ew %e_t1, %e_t1, %bt3 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %e_t2, %e_cp16, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %e_xcur64 = arith.addi %exl, %off64 : i64
            %e_xp64 = llvm.inttoptr %e_xcur64 : i64 to !llvm.ptr
            %e_ccur32 = arith.addi %ecl, %off32 : i64
            %e_cp32 = llvm.inttoptr %e_ccur32 : i64 to !llvm.ptr
            %e_u0 = ame.mls.st %e_t2, %e_xp64, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_u1 = ame.mmul.ew.x %e_u0, %s2b, %e_u0 : (!tile, i64, !tile) -> !tile
            %e_u2 = ame.madd.ew %e_u1, %e_u1, %bt4 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %e_u2, %e_cp32, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %e_xcur80 = arith.addi %exl, %off80 : i64
            %e_xp80 = llvm.inttoptr %e_xcur80 : i64 to !llvm.ptr
            %e_ccur48 = arith.addi %ecl, %off48 : i64
            %e_cp48 = llvm.inttoptr %e_ccur48 : i64 to !llvm.ptr
            %e_v0 = ame.mls.st %e_u2, %e_xp80, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %e_v1 = ame.mmul.ew.x %e_v0, %s2b, %e_v0 : (!tile, i64, !tile) -> !tile
            %e_v2 = ame.madd.ew %e_v1, %e_v1, %bt5 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %e_v2, %e_cp48, %off64 : (!tile, !llvm.ptr, i64) -> ()
        } else {
          // N < 4：没有可用的 4 行窗口。标量路径：有效行读到暂存区，无效行填零，只回写有效行。
          // 组循环。每个组用一个新的类型种子，tile 值不跨控制流边界传递。
          scf.for %group = %c0 to %c6 step %c1 {
            %base = arith.muli %group, %c4 : index
            %scale_idx = arith.minui %group, %c2 : index
            %factor = memref.load %scales[%scale_idx] : memref<3xf32>
            %factorbits32 = arith.bitcast %factor : f32 to i32
          %factorbits = arith.extui %factorbits32 : i32 to i64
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
            %product = ame.mmul.ew.x %x_tile, %factorbits, %x_tile : (!tile, i64, !tile) -> !tile
            %z = ame.madd.ew %product, %product, %b_tile : (!tile, !tile, !tile) -> !tile
            scf.if %sigmoid_group {
              %t = ame.mmul.ew.x %z, %flogbits, %z : (!tile, i64, !tile) -> !tile
              %e = ame.mexp2.ew %t, %t : (!tile, !tile) -> !tile
              %d = ame.madd.ew.x %e, %onebits, %e : (!tile, i64, !tile) -> !tile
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
