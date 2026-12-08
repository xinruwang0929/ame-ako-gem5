// 011: parent 010.
// 运行时的自对齐分派。内核入口的对齐类别随链接地址变化（本评测里 12 个用例有 8 个 ≡ 0 (mod 4)、4 个 ≡ 2），
// 而 010 的热循环只对入口 ≡ 0 的那一类对齐：另外 4 个用例（n1、n4、n7、n16）在满块循环里每块多付约 43 次额外取指。
// 本版让内核自己读取 PC（auipc），取其低两位判断入口类别，在两份代码相同的循环副本里
// 选择 4 字节指令恰好对齐的那一份。两份副本只差几条 2 字节 nop：副本 A 的循环前和它的两个尾部
// 分支里各一条，副本 B 的循环前和 N < 4 分支里各一条；每条的位置都由反汇编审计和探针比较确定。
// 分派本身是每次调用几条标量指令。
//   类别常量 CLASS 等于 auipc 指令在函数内的偏移对 4 取模，由反汇编读出：
//   pclow = (入口 + 偏移) mod 4，入口 ≡ 0 时 pclow == CLASS，此时进入为 ≡ 0 对齐的副本 A。
//   两份副本前的 nop 条数同样由对齐审计决定（副本 A 的循环首指令落在 ≡ 0，副本 B 的落在 ≡ 2）。
// 运算与 010 相同。继承自 010：tanh 形式的 sigmoid、i64 标量、指针比较的循环、暂存区形式的 N < 4 路径。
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
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c7 = arith.constant 7 : index
    %c16i = arith.constant 16 : index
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
    %off128 = arith.constant 128 : i64
    // 自对齐分派用的常量：取 PC 低两位的掩码，以及 auipc 指令偏移对 4 取模得到的类别值。
    %three = arith.constant 3 : i64
    %classconst = arith.constant 2 : i64
    %off96 = arith.constant 96 : i64
    // i64 常量：AME 所有权位、跨步访存的字节步长。
    %zero64 = arith.constant 0 : i64
    %one64 = arith.constant 1 : i64
    %stride0 = arith.constant 0 : i64
    // 浮点常量：0.0 用来得到零 tile（N < 4 路径给暂存区的填充行清零），其余是 post 的常数项 1、pre 的 epsilon。
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 1.0 : f32
    %eps = arith.constant 1.0e-6 : f32
    // 0.5 用于把 scale、bias 减半，也用于 tanh 之后的线性变换。
    %fhalf = arith.constant 0.5 : f32
    // 这些常量的位模式，供标量操作数形式的 AME 指令使用。
    // pre 的常数项 0.5 + epsilon。
    %preoff = arith.addf %fhalf, %eps : f32
    // 先取 i32 位模式，再零扩展成 i64：AME 指令的标量操作数是 XLEN 宽，模拟器取其低 32 位。
    %halfbits32 = arith.bitcast %fhalf : f32 to i32
    %preoffbits32 = arith.bitcast %preoff : f32 to i32
    %onebits32 = arith.bitcast %f1 : f32 to i32
    %halfbits = arith.extui %halfbits32 : i32 to i64
    %preoffbits = arith.extui %preoffbits32 : i32 to i64
    %onebits = arith.extui %onebits32 : i32 to i64
    // 返回给 C 驱动的 i32 状态。
    %ok = arith.constant 0 : i32
    %fail = arith.constant 1 : i32
    // FP32, round-to-nearest-even descriptor, ZTT_DTYPE_FP32_RNE.
    %desc = arith.constant 540016928 : i64
    // 从输入 memref 的第 0 维读取运行时 token 数。
    %n = memref.dim %x, %c0 : memref<?x24xf32>

    // 两块 64 字节对齐的栈暂存区（N < 4 时使用）：4 行 × 24 列的输入副本，同样布局的结果缓冲区。
    %xa = memref.alloca() alignment = 64 : memref<4x24xf32>
    %out = memref.alloca() alignment = 64 : memref<96xf32>
    %xai = memref.extract_aligned_pointer_as_index %xa : memref<4x24xf32> -> index
    %oi = memref.extract_aligned_pointer_as_index %out : memref<96xf32> -> index
    // 输入和输出矩阵的首元素地址。驱动传入的 memref 偏移为 0，行主序，步长就是列数。
    %xi = memref.extract_aligned_pointer_as_index %x : memref<?x24xf32> -> index
    %prei = memref.extract_aligned_pointer_as_index %pre : memref<?x4xf32> -> index
    %posti = memref.extract_aligned_pointer_as_index %post : memref<?x4xf32> -> index
    %combi = memref.extract_aligned_pointer_as_index %comb : memref<?x16xf32> -> index
    %biasi = memref.extract_aligned_pointer_as_index %bias : memref<24xf32> -> index
    %xa64 = arith.index_cast %xai : index to i64
    %o64 = arith.index_cast %oi : index to i64
    %x64 = arith.index_cast %xi : index to i64
    %pre64 = arith.index_cast %prei : index to i64
    %post64 = arith.index_cast %posti : index to i64
    %comb64 = arith.index_cast %combi : index to i64
    %bias64 = arith.index_cast %biasi : index to i64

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
      %bt0x = ame.mls.st %cfg0, %bp0, %stride0 : (!tile, !llvm.ptr, i64) -> !tile
      // pre、post 组的 bias tile 就地减半。
      %bt0 = ame.mmul.ew.x %bt0x, %halfbits, %bt0x : (!tile, i64, !tile) -> !tile
      %bias16 = arith.addi %bias64, %off16 : i64
      %bp1 = llvm.inttoptr %bias16 : i64 to !llvm.ptr
      %seed1 = llvm.mlir.undef : !tile
      %cfg1 = ame.msettyp %seed1, %desc : (!tile, i64) -> !tile
      %bt1x = ame.mls.st %cfg1, %bp1, %stride0 : (!tile, !llvm.ptr, i64) -> !tile
      %bt1 = ame.mmul.ew.x %bt1x, %halfbits, %bt1x : (!tile, i64, !tile) -> !tile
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

      // scale 直接以 mhc_scale 的值作标量乘数：pre、post（减半）、comb（四组共用）。
      %s0 = memref.load %scales[%c0] : memref<3xf32>
      %s1 = memref.load %scales[%c1] : memref<3xf32>
      %s2 = memref.load %scales[%c2] : memref<3xf32>
      %s0h = arith.mulf %s0, %fhalf : f32
      %s1h = arith.mulf %s1, %fhalf : f32
      %s0b32 = arith.bitcast %s0h : f32 to i32
      %s1b32 = arith.bitcast %s1h : f32 to i32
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
      // 自对齐分派：读取本条 auipc 的地址，取低两位，判断内核入口的对齐类别，
      // 在两份只差一条 2 字节 nop 的循环副本中选择 4 字节指令恰好对齐的那一份。
      %pc = llvm.inline_asm has_side_effects "auipc $0, 0", "=r" : () -> i64
      %pclow = arith.andi %pc, %three : i64
      %copy_a = arith.cmpi eq, %pclow, %classconst : i64
      scf.if %copy_a {
        // 副本 A：为入口 ≡ 0 (mod 4) 对齐。
          // 副本 A 的对齐填充（审计确定）。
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
            // 第 0 组：pre。w = z/2 = x × (s0/2) + b/2，t = tanh(w)，pre = 0.5·t + (0.5 + epsilon)。
            %p0 = ame.mls.st %seed, %xp, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %p1 = ame.mmul.ew.x %p0, %s0b, %p0 : (!tile, i64, !tile) -> !tile
            %p2 = ame.madd.ew %p1, %p1, %bt0 : (!tile, !tile, !tile) -> !tile
            // t = tanh(z/2)，pre = 0.5 · t + (0.5 + epsilon)
            %p3 = ame.mtanh.ew %p2, %p2 : (!tile, !tile) -> !tile
            %p4 = ame.mmul.ew.x %p3, %halfbits, %p3 : (!tile, i64, !tile) -> !tile
            %p5 = ame.madd.ew.x %p4, %preoffbits, %p4 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %p5, %pp : (!tile, !llvm.ptr) -> ()
            // 第 1 组：post。w = z/2 同上，post = t + 1。
            %xcur16 = arith.addi %xcur, %off16 : i64
            %xp16 = llvm.inttoptr %xcur16 : i64 to !llvm.ptr
            %q0 = ame.mls.st %p5, %xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %q1 = ame.mmul.ew.x %q0, %s1b, %q0 : (!tile, i64, !tile) -> !tile
            %q2 = ame.madd.ew %q1, %q1, %bt1 : (!tile, !tile, !tile) -> !tile
            // t = tanh(z/2)，post = t + 1
            %q3 = ame.mtanh.ew %q2, %q2 : (!tile, !tile) -> !tile
            %q4 = ame.madd.ew.x %q3, %onebits, %q3 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %q4, %qp : (!tile, !llvm.ptr) -> ()
            // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
            %xcur32 = arith.addi %xcur, %off32 : i64
            %xp32 = llvm.inttoptr %xcur32 : i64 to !llvm.ptr
            %r0 = ame.mls.st %q4, %xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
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
              // 对齐填充（审计确定）：让本分支里的 4 字节指令落在对齐位置；只在N >= 4 且有尾行时执行。
              llvm.inline_asm has_side_effects "nop", "" : () -> ()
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
                // 第 0 组：pre。w = z/2 = x × (s0/2) + b/2，t = tanh(w)，pre = 0.5·t + (0.5 + epsilon)。
                %e_p0 = ame.mls.st %loop#0, %e_xp, %off96 : (!tile, !llvm.ptr, i64) -> !tile
                %e_p1 = ame.mmul.ew.x %e_p0, %s0b, %e_p0 : (!tile, i64, !tile) -> !tile
                %e_p2 = ame.madd.ew %e_p1, %e_p1, %bt0 : (!tile, !tile, !tile) -> !tile
                // t = tanh(z/2)，pre = 0.5 · t + (0.5 + epsilon)
                %e_p3 = ame.mtanh.ew %e_p2, %e_p2 : (!tile, !tile) -> !tile
                %e_p4 = ame.mmul.ew.x %e_p3, %halfbits, %e_p3 : (!tile, i64, !tile) -> !tile
                %e_p5 = ame.madd.ew.x %e_p4, %preoffbits, %e_p4 : (!tile, i64, !tile) -> !tile
                ame.mss.rm %e_p5, %e_pp : (!tile, !llvm.ptr) -> ()
                // 第 1 组：post。w = z/2 同上，post = t + 1。
                %e_xcur16 = arith.addi %exl, %off16 : i64
                %e_xp16 = llvm.inttoptr %e_xcur16 : i64 to !llvm.ptr
                %e_q0 = ame.mls.st %e_p5, %e_xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
                %e_q1 = ame.mmul.ew.x %e_q0, %s1b, %e_q0 : (!tile, i64, !tile) -> !tile
                %e_q2 = ame.madd.ew %e_q1, %e_q1, %bt1 : (!tile, !tile, !tile) -> !tile
                // t = tanh(z/2)，post = t + 1
                %e_q3 = ame.mtanh.ew %e_q2, %e_q2 : (!tile, !tile) -> !tile
                %e_q4 = ame.madd.ew.x %e_q3, %onebits, %e_q3 : (!tile, i64, !tile) -> !tile
                ame.mss.rm %e_q4, %e_qp : (!tile, !llvm.ptr) -> ()
                // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
                %e_xcur32 = arith.addi %exl, %off32 : i64
                %e_xp32 = llvm.inttoptr %e_xcur32 : i64 to !llvm.ptr
                %e_r0 = ame.mls.st %e_q4, %e_xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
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
              // N < 4：没有落在有效范围内的 4 行窗口。
              // 对齐填充（审计确定）：让本分支里的 4 字节指令落在对齐位置；只在N < 4时执行。
              llvm.inline_asm has_side_effects "nop", "" : () -> ()
              // (1) 暂存区 xa：行 [N, 4) 清零。零 tile 由循环初值（类型已配置、内容无关）乘 0 得到。
              %zbits32 = arith.bitcast %f0 : f32 to i32
              %zbits = arith.extui %zbits32 : i32 to i64
              %ztile = ame.mmul.ew.x %loop#0, %zbits, %loop#0 : (!tile, i64, !tile) -> !tile
              scf.for %r = %n to %c4 step %c1 iter_args(%aw = %xa64) -> (i64) {
                %ap0 = llvm.inttoptr %aw : i64 to !llvm.ptr
                ame.mss.rm %ztile, %ap0 : (!tile, !llvm.ptr) -> ()
                %aw32 = arith.addi %aw, %off32 : i64
                %ap1 = llvm.inttoptr %aw32 : i64 to !llvm.ptr
                ame.mss.rm %ztile, %ap1 : (!tile, !llvm.ptr) -> ()
                %anext = arith.addi %aw, %off96 : i64
                scf.yield %anext : i64
              }
              // (2) 行 [0, N)：每行两次 64 字节搬运，读 x 不越过行尾。
              %ci:3 = scf.for %r = %c0 to %n step %c1 iter_args(
                  %seedc = %ztile, %xw = %x64, %aw = %xa64) -> (!tile, i64, i64) {
                %xp0 = llvm.inttoptr %xw : i64 to !llvm.ptr
                %t0 = ame.mls.st %seedc, %xp0, %off16 : (!tile, !llvm.ptr, i64) -> !tile
                %ap0 = llvm.inttoptr %aw : i64 to !llvm.ptr
                ame.mss.rm %t0, %ap0 : (!tile, !llvm.ptr) -> ()
                %xw32 = arith.addi %xw, %off32 : i64
                %xp1 = llvm.inttoptr %xw32 : i64 to !llvm.ptr
                %t1 = ame.mls.st %t0, %xp1, %off16 : (!tile, !llvm.ptr, i64) -> !tile
                %aw32 = arith.addi %aw, %off32 : i64
                %ap1 = llvm.inttoptr %aw32 : i64 to !llvm.ptr
                ame.mss.rm %t1, %ap1 : (!tile, !llvm.ptr) -> ()
                %xnext = arith.addi %xw, %off96 : i64
                %anext = arith.addi %aw, %off96 : i64
                scf.yield %t1, %xnext, %anext : !tile, i64, i64
              }
              // (3) 在暂存区上执行与满块相同的循环体。结果缓冲区 out 的布局：pre、post 各 4×4，comb 4×16。
              %scw = arith.addi %o64, %off128 : i64
              %sqw = arith.addi %o64, %off64 : i64
            %s_xp = llvm.inttoptr %xa64 : i64 to !llvm.ptr
            %s_cp = llvm.inttoptr %scw : i64 to !llvm.ptr
            %s_pp = llvm.inttoptr %o64 : i64 to !llvm.ptr
            %s_qp = llvm.inttoptr %sqw : i64 to !llvm.ptr
            // 第 0 组：pre。w = z/2 = x × (s0/2) + b/2，t = tanh(w)，pre = 0.5·t + (0.5 + epsilon)。
            %s_p0 = ame.mls.st %ci#0, %s_xp, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %s_p1 = ame.mmul.ew.x %s_p0, %s0b, %s_p0 : (!tile, i64, !tile) -> !tile
            %s_p2 = ame.madd.ew %s_p1, %s_p1, %bt0 : (!tile, !tile, !tile) -> !tile
            // t = tanh(z/2)，pre = 0.5 · t + (0.5 + epsilon)
            %s_p3 = ame.mtanh.ew %s_p2, %s_p2 : (!tile, !tile) -> !tile
            %s_p4 = ame.mmul.ew.x %s_p3, %halfbits, %s_p3 : (!tile, i64, !tile) -> !tile
            %s_p5 = ame.madd.ew.x %s_p4, %preoffbits, %s_p4 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %s_p5, %s_pp : (!tile, !llvm.ptr) -> ()
            // 第 1 组：post。w = z/2 同上，post = t + 1。
            %s_xcur16 = arith.addi %xa64, %off16 : i64
            %s_xp16 = llvm.inttoptr %s_xcur16 : i64 to !llvm.ptr
            %s_q0 = ame.mls.st %s_p5, %s_xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %s_q1 = ame.mmul.ew.x %s_q0, %s1b, %s_q0 : (!tile, i64, !tile) -> !tile
            %s_q2 = ame.madd.ew %s_q1, %s_q1, %bt1 : (!tile, !tile, !tile) -> !tile
            // t = tanh(z/2)，post = t + 1
            %s_q3 = ame.mtanh.ew %s_q2, %s_q2 : (!tile, !tile) -> !tile
            %s_q4 = ame.madd.ew.x %s_q3, %onebits, %s_q3 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %s_q4, %s_qp : (!tile, !llvm.ptr) -> ()
            // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
            %s_xcur32 = arith.addi %xa64, %off32 : i64
            %s_xp32 = llvm.inttoptr %s_xcur32 : i64 to !llvm.ptr
            %s_r0 = ame.mls.st %s_q4, %s_xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %s_r1 = ame.mmul.ew.x %s_r0, %s2b, %s_r0 : (!tile, i64, !tile) -> !tile
            %s_r2 = ame.madd.ew %s_r1, %s_r1, %bt2 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %s_r2, %s_cp, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %s_xcur48 = arith.addi %xa64, %off48 : i64
            %s_xp48 = llvm.inttoptr %s_xcur48 : i64 to !llvm.ptr
            %s_ccur16 = arith.addi %scw, %off16 : i64
            %s_cp16 = llvm.inttoptr %s_ccur16 : i64 to !llvm.ptr
            %s_t0 = ame.mls.st %s_r2, %s_xp48, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %s_t1 = ame.mmul.ew.x %s_t0, %s2b, %s_t0 : (!tile, i64, !tile) -> !tile
            %s_t2 = ame.madd.ew %s_t1, %s_t1, %bt3 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %s_t2, %s_cp16, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %s_xcur64 = arith.addi %xa64, %off64 : i64
            %s_xp64 = llvm.inttoptr %s_xcur64 : i64 to !llvm.ptr
            %s_ccur32 = arith.addi %scw, %off32 : i64
            %s_cp32 = llvm.inttoptr %s_ccur32 : i64 to !llvm.ptr
            %s_u0 = ame.mls.st %s_t2, %s_xp64, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %s_u1 = ame.mmul.ew.x %s_u0, %s2b, %s_u0 : (!tile, i64, !tile) -> !tile
            %s_u2 = ame.madd.ew %s_u1, %s_u1, %bt4 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %s_u2, %s_cp32, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %s_xcur80 = arith.addi %xa64, %off80 : i64
            %s_xp80 = llvm.inttoptr %s_xcur80 : i64 to !llvm.ptr
            %s_ccur48 = arith.addi %scw, %off48 : i64
            %s_cp48 = llvm.inttoptr %s_ccur48 : i64 to !llvm.ptr
            %s_v0 = ame.mls.st %s_u2, %s_xp80, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %s_v1 = ame.mmul.ew.x %s_v0, %s2b, %s_v0 : (!tile, i64, !tile) -> !tile
            %s_v2 = ame.madd.ew %s_v1, %s_v1, %bt5 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %s_v2, %s_cp48, %off64 : (!tile, !llvm.ptr, i64) -> ()
              // (4) 只把有效行搬回 pre/post/comb。out 的布局与循环体的写回方式一致：
              //     全部 pre 行（16 字节一行）、全部 post 行、全部 comb 行（64 字节一行）。
              %oc0 = arith.addi %o64, %off128 : i64
              scf.for %r = %c0 to %n step %c1 iter_args(
                  %seedo = %s_v2, %ow = %oc0, %pw = %pre64, %qw = %post64, %cw = %comb64)
                  -> (!tile, i64, i64, i64, i64) {
                // comb：一行 64 字节。
                %ocp = llvm.inttoptr %ow : i64 to !llvm.ptr
                %tc = ame.mls.rm %seedo, %ocp : (!tile, !llvm.ptr) -> !tile
                %cp = llvm.inttoptr %cw : i64 to !llvm.ptr
                ame.mss.rm %tc, %cp : (!tile, !llvm.ptr) -> ()
                // pre、post：每行 4 个 float，标量访存。pre 的第 r 行在 out 的 float 偏移 4r 处，post 在其后 16 个 float。
                %pr0 = arith.muli %r, %c4 : index
                %pr1 = arith.addi %pr0, %c1 : index
                %pr2 = arith.addi %pr0, %c2 : index
                %pr3 = arith.addi %pr0, %c3 : index
                %qr0 = arith.addi %pr0, %c16i : index
                %qr1 = arith.addi %pr1, %c16i : index
                %qr2 = arith.addi %pr2, %c16i : index
                %qr3 = arith.addi %pr3, %c16i : index
                %pv0 = memref.load %out[%pr0] : memref<96xf32>
                %pv1 = memref.load %out[%pr1] : memref<96xf32>
                %pv2 = memref.load %out[%pr2] : memref<96xf32>
                %pv3 = memref.load %out[%pr3] : memref<96xf32>
                memref.store %pv0, %pre[%r, %c0] : memref<?x4xf32>
                memref.store %pv1, %pre[%r, %c1] : memref<?x4xf32>
                memref.store %pv2, %pre[%r, %c2] : memref<?x4xf32>
                memref.store %pv3, %pre[%r, %c3] : memref<?x4xf32>
                %qv0 = memref.load %out[%qr0] : memref<96xf32>
                %qv1 = memref.load %out[%qr1] : memref<96xf32>
                %qv2 = memref.load %out[%qr2] : memref<96xf32>
                %qv3 = memref.load %out[%qr3] : memref<96xf32>
                memref.store %qv0, %post[%r, %c0] : memref<?x4xf32>
                memref.store %qv1, %post[%r, %c1] : memref<?x4xf32>
                memref.store %qv2, %post[%r, %c2] : memref<?x4xf32>
                memref.store %qv3, %post[%r, %c3] : memref<?x4xf32>
                %onext = arith.addi %ow, %off64 : i64
                %pnext = arith.addi %pw, %off16 : i64
                %qnext = arith.addi %qw, %off16 : i64
                %cnext = arith.addi %cw, %off64 : i64
                scf.yield %tc, %onext, %pnext, %qnext, %cnext : !tile, i64, i64, i64, i64
              }
            }
          }
      } else {
        // 副本 B：为入口 ≡ 2 (mod 4) 对齐，代码与副本 A 相同。
          // 副本 B 的对齐填充（审计确定）：使副本 B 的循环首指令相对副本 A 偏移 2 字节。
          llvm.inline_asm has_side_effects "nop", "" : () -> ()
          %b_loop:5 = scf.while (%b_seed = %cfgx, %b_xcur = %x64, %b_ccur = %comb64, %b_pcur = %pre64, %b_qcur = %post64)
              : (!tile, i64, i64, i64, i64) -> (!tile, i64, i64, i64, i64) {
            %b_more = arith.cmpi ult, %b_xcur, %xend : i64
            scf.condition(%b_more) %b_seed, %b_xcur, %b_ccur, %b_pcur, %b_qcur : !tile, i64, i64, i64, i64
          } do {
          ^bb0(%b_seed: !tile, %b_xcur: i64, %b_ccur: i64, %b_pcur: i64, %b_qcur: i64):
            %b_xp = llvm.inttoptr %b_xcur : i64 to !llvm.ptr
            %b_cp = llvm.inttoptr %b_ccur : i64 to !llvm.ptr
            %b_pp = llvm.inttoptr %b_pcur : i64 to !llvm.ptr
            %b_qp = llvm.inttoptr %b_qcur : i64 to !llvm.ptr
            // 第 0 组：pre。w = z/2 = x × (s0/2) + b/2，t = tanh(w)，pre = 0.5·t + (0.5 + epsilon)。
            %b_p0 = ame.mls.st %b_seed, %b_xp, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_p1 = ame.mmul.ew.x %b_p0, %s0b, %b_p0 : (!tile, i64, !tile) -> !tile
            %b_p2 = ame.madd.ew %b_p1, %b_p1, %bt0 : (!tile, !tile, !tile) -> !tile
            // t = tanh(z/2)，pre = 0.5 · t + (0.5 + epsilon)
            %b_p3 = ame.mtanh.ew %b_p2, %b_p2 : (!tile, !tile) -> !tile
            %b_p4 = ame.mmul.ew.x %b_p3, %halfbits, %b_p3 : (!tile, i64, !tile) -> !tile
            %b_p5 = ame.madd.ew.x %b_p4, %preoffbits, %b_p4 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %b_p5, %b_pp : (!tile, !llvm.ptr) -> ()
            // 第 1 组：post。w = z/2 同上，post = t + 1。
            %b_xcur16 = arith.addi %b_xcur, %off16 : i64
            %b_xp16 = llvm.inttoptr %b_xcur16 : i64 to !llvm.ptr
            %b_q0 = ame.mls.st %b_p5, %b_xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_q1 = ame.mmul.ew.x %b_q0, %s1b, %b_q0 : (!tile, i64, !tile) -> !tile
            %b_q2 = ame.madd.ew %b_q1, %b_q1, %bt1 : (!tile, !tile, !tile) -> !tile
            // t = tanh(z/2)，post = t + 1
            %b_q3 = ame.mtanh.ew %b_q2, %b_q2 : (!tile, !tile) -> !tile
            %b_q4 = ame.madd.ew.x %b_q3, %onebits, %b_q3 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %b_q4, %b_qp : (!tile, !llvm.ptr) -> ()
            // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
            %b_xcur32 = arith.addi %b_xcur, %off32 : i64
            %b_xp32 = llvm.inttoptr %b_xcur32 : i64 to !llvm.ptr
            %b_r0 = ame.mls.st %b_q4, %b_xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_r1 = ame.mmul.ew.x %b_r0, %s2b, %b_r0 : (!tile, i64, !tile) -> !tile
            %b_r2 = ame.madd.ew %b_r1, %b_r1, %bt2 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %b_r2, %b_cp, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %b_xcur48 = arith.addi %b_xcur, %off48 : i64
            %b_xp48 = llvm.inttoptr %b_xcur48 : i64 to !llvm.ptr
            %b_ccur16 = arith.addi %b_ccur, %off16 : i64
            %b_cp16 = llvm.inttoptr %b_ccur16 : i64 to !llvm.ptr
            %b_t0 = ame.mls.st %b_r2, %b_xp48, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_t1 = ame.mmul.ew.x %b_t0, %s2b, %b_t0 : (!tile, i64, !tile) -> !tile
            %b_t2 = ame.madd.ew %b_t1, %b_t1, %bt3 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %b_t2, %b_cp16, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %b_xcur64 = arith.addi %b_xcur, %off64 : i64
            %b_xp64 = llvm.inttoptr %b_xcur64 : i64 to !llvm.ptr
            %b_ccur32 = arith.addi %b_ccur, %off32 : i64
            %b_cp32 = llvm.inttoptr %b_ccur32 : i64 to !llvm.ptr
            %b_u0 = ame.mls.st %b_t2, %b_xp64, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_u1 = ame.mmul.ew.x %b_u0, %s2b, %b_u0 : (!tile, i64, !tile) -> !tile
            %b_u2 = ame.madd.ew %b_u1, %b_u1, %bt4 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %b_u2, %b_cp32, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %b_xcur80 = arith.addi %b_xcur, %off80 : i64
            %b_xp80 = llvm.inttoptr %b_xcur80 : i64 to !llvm.ptr
            %b_ccur48 = arith.addi %b_ccur, %off48 : i64
            %b_cp48 = llvm.inttoptr %b_ccur48 : i64 to !llvm.ptr
            %b_v0 = ame.mls.st %b_u2, %b_xp80, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_v1 = ame.mmul.ew.x %b_v0, %s2b, %b_v0 : (!tile, i64, !tile) -> !tile
            %b_v2 = ame.madd.ew %b_v1, %b_v1, %bt5 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %b_v2, %b_cp48, %off64 : (!tile, !llvm.ptr, i64) -> ()
            // 推进到下一块。
            %b_xnext = arith.addi %b_xcur, %off384 : i64
            %b_cnext = arith.addi %b_ccur, %off256 : i64
            %b_pnext = arith.addi %b_pcur, %off64 : i64
            %b_qnext = arith.addi %b_qcur, %off64 : i64
            scf.yield %b_v2, %b_xnext, %b_cnext, %b_pnext, %b_qnext : !tile, i64, i64, i64, i64
          }
          // 尾部：N = 4k + r。
          %b_rem = arith.remsi %n, %c4 : index
          %b_has_tail = arith.cmpi ne, %b_rem, %c0 : index
          scf.if %b_has_tail {
            %b_ge4 = arith.cmpi uge, %n, %c4 : index
            scf.if %b_ge4 {
              // N >= 4：一个落在有效范围内的窗口 [N-4, N)，按满块的方式处理这 4 行。
              %b_last = arith.subi %n, %c4 : index
              %b_last64 = arith.index_cast %b_last : index to i64
              %b_xlast = arith.muli %b_last64, %off96 : i64
              %b_exl = arith.addi %x64, %b_xlast : i64
              %b_clast = arith.muli %b_last64, %off64 : i64
              %b_ecl = arith.addi %comb64, %b_clast : i64
              %b_plast = arith.muli %b_last64, %off16 : i64
              %b_epl = arith.addi %pre64, %b_plast : i64
              %b_eql = arith.addi %post64, %b_plast : i64
                %b_e_xp = llvm.inttoptr %b_exl : i64 to !llvm.ptr
                %b_e_cp = llvm.inttoptr %b_ecl : i64 to !llvm.ptr
                %b_e_pp = llvm.inttoptr %b_epl : i64 to !llvm.ptr
                %b_e_qp = llvm.inttoptr %b_eql : i64 to !llvm.ptr
                // 第 0 组：pre。w = z/2 = x × (s0/2) + b/2，t = tanh(w)，pre = 0.5·t + (0.5 + epsilon)。
                %b_e_p0 = ame.mls.st %b_loop#0, %b_e_xp, %off96 : (!tile, !llvm.ptr, i64) -> !tile
                %b_e_p1 = ame.mmul.ew.x %b_e_p0, %s0b, %b_e_p0 : (!tile, i64, !tile) -> !tile
                %b_e_p2 = ame.madd.ew %b_e_p1, %b_e_p1, %bt0 : (!tile, !tile, !tile) -> !tile
                // t = tanh(z/2)，pre = 0.5 · t + (0.5 + epsilon)
                %b_e_p3 = ame.mtanh.ew %b_e_p2, %b_e_p2 : (!tile, !tile) -> !tile
                %b_e_p4 = ame.mmul.ew.x %b_e_p3, %halfbits, %b_e_p3 : (!tile, i64, !tile) -> !tile
                %b_e_p5 = ame.madd.ew.x %b_e_p4, %preoffbits, %b_e_p4 : (!tile, i64, !tile) -> !tile
                ame.mss.rm %b_e_p5, %b_e_pp : (!tile, !llvm.ptr) -> ()
                // 第 1 组：post。w = z/2 同上，post = t + 1。
                %b_e_xcur16 = arith.addi %b_exl, %off16 : i64
                %b_e_xp16 = llvm.inttoptr %b_e_xcur16 : i64 to !llvm.ptr
                %b_e_q0 = ame.mls.st %b_e_p5, %b_e_xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
                %b_e_q1 = ame.mmul.ew.x %b_e_q0, %s1b, %b_e_q0 : (!tile, i64, !tile) -> !tile
                %b_e_q2 = ame.madd.ew %b_e_q1, %b_e_q1, %bt1 : (!tile, !tile, !tile) -> !tile
                // t = tanh(z/2)，post = t + 1
                %b_e_q3 = ame.mtanh.ew %b_e_q2, %b_e_q2 : (!tile, !tile) -> !tile
                %b_e_q4 = ame.madd.ew.x %b_e_q3, %onebits, %b_e_q3 : (!tile, i64, !tile) -> !tile
                ame.mss.rm %b_e_q4, %b_e_qp : (!tile, !llvm.ptr) -> ()
                // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
                %b_e_xcur32 = arith.addi %b_exl, %off32 : i64
                %b_e_xp32 = llvm.inttoptr %b_e_xcur32 : i64 to !llvm.ptr
                %b_e_r0 = ame.mls.st %b_e_q4, %b_e_xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
                %b_e_r1 = ame.mmul.ew.x %b_e_r0, %s2b, %b_e_r0 : (!tile, i64, !tile) -> !tile
                %b_e_r2 = ame.madd.ew %b_e_r1, %b_e_r1, %bt2 : (!tile, !tile, !tile) -> !tile
                ame.mss.st %b_e_r2, %b_e_cp, %off64 : (!tile, !llvm.ptr, i64) -> ()
                %b_e_xcur48 = arith.addi %b_exl, %off48 : i64
                %b_e_xp48 = llvm.inttoptr %b_e_xcur48 : i64 to !llvm.ptr
                %b_e_ccur16 = arith.addi %b_ecl, %off16 : i64
                %b_e_cp16 = llvm.inttoptr %b_e_ccur16 : i64 to !llvm.ptr
                %b_e_t0 = ame.mls.st %b_e_r2, %b_e_xp48, %off96 : (!tile, !llvm.ptr, i64) -> !tile
                %b_e_t1 = ame.mmul.ew.x %b_e_t0, %s2b, %b_e_t0 : (!tile, i64, !tile) -> !tile
                %b_e_t2 = ame.madd.ew %b_e_t1, %b_e_t1, %bt3 : (!tile, !tile, !tile) -> !tile
                ame.mss.st %b_e_t2, %b_e_cp16, %off64 : (!tile, !llvm.ptr, i64) -> ()
                %b_e_xcur64 = arith.addi %b_exl, %off64 : i64
                %b_e_xp64 = llvm.inttoptr %b_e_xcur64 : i64 to !llvm.ptr
                %b_e_ccur32 = arith.addi %b_ecl, %off32 : i64
                %b_e_cp32 = llvm.inttoptr %b_e_ccur32 : i64 to !llvm.ptr
                %b_e_u0 = ame.mls.st %b_e_t2, %b_e_xp64, %off96 : (!tile, !llvm.ptr, i64) -> !tile
                %b_e_u1 = ame.mmul.ew.x %b_e_u0, %s2b, %b_e_u0 : (!tile, i64, !tile) -> !tile
                %b_e_u2 = ame.madd.ew %b_e_u1, %b_e_u1, %bt4 : (!tile, !tile, !tile) -> !tile
                ame.mss.st %b_e_u2, %b_e_cp32, %off64 : (!tile, !llvm.ptr, i64) -> ()
                %b_e_xcur80 = arith.addi %b_exl, %off80 : i64
                %b_e_xp80 = llvm.inttoptr %b_e_xcur80 : i64 to !llvm.ptr
                %b_e_ccur48 = arith.addi %b_ecl, %off48 : i64
                %b_e_cp48 = llvm.inttoptr %b_e_ccur48 : i64 to !llvm.ptr
                %b_e_v0 = ame.mls.st %b_e_u2, %b_e_xp80, %off96 : (!tile, !llvm.ptr, i64) -> !tile
                %b_e_v1 = ame.mmul.ew.x %b_e_v0, %s2b, %b_e_v0 : (!tile, i64, !tile) -> !tile
                %b_e_v2 = ame.madd.ew %b_e_v1, %b_e_v1, %bt5 : (!tile, !tile, !tile) -> !tile
                ame.mss.st %b_e_v2, %b_e_cp48, %off64 : (!tile, !llvm.ptr, i64) -> ()
            } else {
              // N < 4：没有落在有效范围内的 4 行窗口。
              // 对齐填充（审计确定）：让本分支里的 4 字节指令落在对齐位置；只在N < 4时执行。
              llvm.inline_asm has_side_effects "nop", "" : () -> ()
              // (1) 暂存区 xa：行 [N, 4) 清零。零 tile 由循环初值（类型已配置、内容无关）乘 0 得到。
              %b_zbits32 = arith.bitcast %f0 : f32 to i32
              %b_zbits = arith.extui %b_zbits32 : i32 to i64
              %b_ztile = ame.mmul.ew.x %b_loop#0, %b_zbits, %b_loop#0 : (!tile, i64, !tile) -> !tile
              scf.for %b_r = %n to %c4 step %c1 iter_args(%b_aw = %xa64) -> (i64) {
                %b_ap0 = llvm.inttoptr %b_aw : i64 to !llvm.ptr
                ame.mss.rm %b_ztile, %b_ap0 : (!tile, !llvm.ptr) -> ()
                %b_aw32 = arith.addi %b_aw, %off32 : i64
                %b_ap1 = llvm.inttoptr %b_aw32 : i64 to !llvm.ptr
                ame.mss.rm %b_ztile, %b_ap1 : (!tile, !llvm.ptr) -> ()
                %b_anext = arith.addi %b_aw, %off96 : i64
                scf.yield %b_anext : i64
              }
              // (2) 行 [0, N)：每行两次 64 字节搬运，读 x 不越过行尾。
              %b_ci:3 = scf.for %b_r = %c0 to %n step %c1 iter_args(
                  %b_seedc = %b_ztile, %b_xw = %x64, %b_aw = %xa64) -> (!tile, i64, i64) {
                %b_xp0 = llvm.inttoptr %b_xw : i64 to !llvm.ptr
                %b_t0 = ame.mls.st %b_seedc, %b_xp0, %off16 : (!tile, !llvm.ptr, i64) -> !tile
                %b_ap0 = llvm.inttoptr %b_aw : i64 to !llvm.ptr
                ame.mss.rm %b_t0, %b_ap0 : (!tile, !llvm.ptr) -> ()
                %b_xw32 = arith.addi %b_xw, %off32 : i64
                %b_xp1 = llvm.inttoptr %b_xw32 : i64 to !llvm.ptr
                %b_t1 = ame.mls.st %b_t0, %b_xp1, %off16 : (!tile, !llvm.ptr, i64) -> !tile
                %b_aw32 = arith.addi %b_aw, %off32 : i64
                %b_ap1 = llvm.inttoptr %b_aw32 : i64 to !llvm.ptr
                ame.mss.rm %b_t1, %b_ap1 : (!tile, !llvm.ptr) -> ()
                %b_xnext = arith.addi %b_xw, %off96 : i64
                %b_anext = arith.addi %b_aw, %off96 : i64
                scf.yield %b_t1, %b_xnext, %b_anext : !tile, i64, i64
              }
              // (3) 在暂存区上执行与满块相同的循环体。结果缓冲区 out 的布局：pre、post 各 4×4，comb 4×16。
              %b_scw = arith.addi %o64, %off128 : i64
              %b_sqw = arith.addi %o64, %off64 : i64
            %b_s_xp = llvm.inttoptr %xa64 : i64 to !llvm.ptr
            %b_s_cp = llvm.inttoptr %b_scw : i64 to !llvm.ptr
            %b_s_pp = llvm.inttoptr %o64 : i64 to !llvm.ptr
            %b_s_qp = llvm.inttoptr %b_sqw : i64 to !llvm.ptr
            // 第 0 组：pre。w = z/2 = x × (s0/2) + b/2，t = tanh(w)，pre = 0.5·t + (0.5 + epsilon)。
            %b_s_p0 = ame.mls.st %b_ci#0, %b_s_xp, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_s_p1 = ame.mmul.ew.x %b_s_p0, %s0b, %b_s_p0 : (!tile, i64, !tile) -> !tile
            %b_s_p2 = ame.madd.ew %b_s_p1, %b_s_p1, %bt0 : (!tile, !tile, !tile) -> !tile
            // t = tanh(z/2)，pre = 0.5 · t + (0.5 + epsilon)
            %b_s_p3 = ame.mtanh.ew %b_s_p2, %b_s_p2 : (!tile, !tile) -> !tile
            %b_s_p4 = ame.mmul.ew.x %b_s_p3, %halfbits, %b_s_p3 : (!tile, i64, !tile) -> !tile
            %b_s_p5 = ame.madd.ew.x %b_s_p4, %preoffbits, %b_s_p4 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %b_s_p5, %b_s_pp : (!tile, !llvm.ptr) -> ()
            // 第 1 组：post。w = z/2 同上，post = t + 1。
            %b_s_xcur16 = arith.addi %xa64, %off16 : i64
            %b_s_xp16 = llvm.inttoptr %b_s_xcur16 : i64 to !llvm.ptr
            %b_s_q0 = ame.mls.st %b_s_p5, %b_s_xp16, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_s_q1 = ame.mmul.ew.x %b_s_q0, %s1b, %b_s_q0 : (!tile, i64, !tile) -> !tile
            %b_s_q2 = ame.madd.ew %b_s_q1, %b_s_q1, %bt1 : (!tile, !tile, !tile) -> !tile
            // t = tanh(z/2)，post = t + 1
            %b_s_q3 = ame.mtanh.ew %b_s_q2, %b_s_q2 : (!tile, !tile) -> !tile
            %b_s_q4 = ame.madd.ew.x %b_s_q3, %onebits, %b_s_q3 : (!tile, i64, !tile) -> !tile
            ame.mss.rm %b_s_q4, %b_s_qp : (!tile, !llvm.ptr) -> ()
            // 第 2–5 组：comb。z = x × s2 + b 直接写回，四行各 16 字节，行间步长 64 字节。
            %b_s_xcur32 = arith.addi %xa64, %off32 : i64
            %b_s_xp32 = llvm.inttoptr %b_s_xcur32 : i64 to !llvm.ptr
            %b_s_r0 = ame.mls.st %b_s_q4, %b_s_xp32, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_s_r1 = ame.mmul.ew.x %b_s_r0, %s2b, %b_s_r0 : (!tile, i64, !tile) -> !tile
            %b_s_r2 = ame.madd.ew %b_s_r1, %b_s_r1, %bt2 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %b_s_r2, %b_s_cp, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %b_s_xcur48 = arith.addi %xa64, %off48 : i64
            %b_s_xp48 = llvm.inttoptr %b_s_xcur48 : i64 to !llvm.ptr
            %b_s_ccur16 = arith.addi %b_scw, %off16 : i64
            %b_s_cp16 = llvm.inttoptr %b_s_ccur16 : i64 to !llvm.ptr
            %b_s_t0 = ame.mls.st %b_s_r2, %b_s_xp48, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_s_t1 = ame.mmul.ew.x %b_s_t0, %s2b, %b_s_t0 : (!tile, i64, !tile) -> !tile
            %b_s_t2 = ame.madd.ew %b_s_t1, %b_s_t1, %bt3 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %b_s_t2, %b_s_cp16, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %b_s_xcur64 = arith.addi %xa64, %off64 : i64
            %b_s_xp64 = llvm.inttoptr %b_s_xcur64 : i64 to !llvm.ptr
            %b_s_ccur32 = arith.addi %b_scw, %off32 : i64
            %b_s_cp32 = llvm.inttoptr %b_s_ccur32 : i64 to !llvm.ptr
            %b_s_u0 = ame.mls.st %b_s_t2, %b_s_xp64, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_s_u1 = ame.mmul.ew.x %b_s_u0, %s2b, %b_s_u0 : (!tile, i64, !tile) -> !tile
            %b_s_u2 = ame.madd.ew %b_s_u1, %b_s_u1, %bt4 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %b_s_u2, %b_s_cp32, %off64 : (!tile, !llvm.ptr, i64) -> ()
            %b_s_xcur80 = arith.addi %xa64, %off80 : i64
            %b_s_xp80 = llvm.inttoptr %b_s_xcur80 : i64 to !llvm.ptr
            %b_s_ccur48 = arith.addi %b_scw, %off48 : i64
            %b_s_cp48 = llvm.inttoptr %b_s_ccur48 : i64 to !llvm.ptr
            %b_s_v0 = ame.mls.st %b_s_u2, %b_s_xp80, %off96 : (!tile, !llvm.ptr, i64) -> !tile
            %b_s_v1 = ame.mmul.ew.x %b_s_v0, %s2b, %b_s_v0 : (!tile, i64, !tile) -> !tile
            %b_s_v2 = ame.madd.ew %b_s_v1, %b_s_v1, %bt5 : (!tile, !tile, !tile) -> !tile
            ame.mss.st %b_s_v2, %b_s_cp48, %off64 : (!tile, !llvm.ptr, i64) -> ()
              // (4) 只把有效行搬回 pre/post/comb。out 的布局与循环体的写回方式一致：
              //     全部 pre 行（16 字节一行）、全部 post 行、全部 comb 行（64 字节一行）。
              %b_oc0 = arith.addi %o64, %off128 : i64
              scf.for %b_r = %c0 to %n step %c1 iter_args(
                  %b_seedo = %b_s_v2, %b_ow = %b_oc0, %b_pw = %pre64, %b_qw = %post64, %b_cw = %comb64)
                  -> (!tile, i64, i64, i64, i64) {
                // comb：一行 64 字节。
                %b_ocp = llvm.inttoptr %b_ow : i64 to !llvm.ptr
                %b_tc = ame.mls.rm %b_seedo, %b_ocp : (!tile, !llvm.ptr) -> !tile
                %b_cp = llvm.inttoptr %b_cw : i64 to !llvm.ptr
                ame.mss.rm %b_tc, %b_cp : (!tile, !llvm.ptr) -> ()
                // pre、post：每行 4 个 float，标量访存。pre 的第 r 行在 out 的 float 偏移 4r 处，post 在其后 16 个 float。
                %b_pr0 = arith.muli %b_r, %c4 : index
                %b_pr1 = arith.addi %b_pr0, %c1 : index
                %b_pr2 = arith.addi %b_pr0, %c2 : index
                %b_pr3 = arith.addi %b_pr0, %c3 : index
                %b_qr0 = arith.addi %b_pr0, %c16i : index
                %b_qr1 = arith.addi %b_pr1, %c16i : index
                %b_qr2 = arith.addi %b_pr2, %c16i : index
                %b_qr3 = arith.addi %b_pr3, %c16i : index
                %b_pv0 = memref.load %out[%b_pr0] : memref<96xf32>
                %b_pv1 = memref.load %out[%b_pr1] : memref<96xf32>
                %b_pv2 = memref.load %out[%b_pr2] : memref<96xf32>
                %b_pv3 = memref.load %out[%b_pr3] : memref<96xf32>
                memref.store %b_pv0, %pre[%b_r, %c0] : memref<?x4xf32>
                memref.store %b_pv1, %pre[%b_r, %c1] : memref<?x4xf32>
                memref.store %b_pv2, %pre[%b_r, %c2] : memref<?x4xf32>
                memref.store %b_pv3, %pre[%b_r, %c3] : memref<?x4xf32>
                %b_qv0 = memref.load %out[%b_qr0] : memref<96xf32>
                %b_qv1 = memref.load %out[%b_qr1] : memref<96xf32>
                %b_qv2 = memref.load %out[%b_qr2] : memref<96xf32>
                %b_qv3 = memref.load %out[%b_qr3] : memref<96xf32>
                memref.store %b_qv0, %post[%b_r, %c0] : memref<?x4xf32>
                memref.store %b_qv1, %post[%b_r, %c1] : memref<?x4xf32>
                memref.store %b_qv2, %post[%b_r, %c2] : memref<?x4xf32>
                memref.store %b_qv3, %post[%b_r, %c3] : memref<?x4xf32>
                %b_onext = arith.addi %b_ow, %off64 : i64
                %b_pnext = arith.addi %b_pw, %off16 : i64
                %b_qnext = arith.addi %b_qw, %off16 : i64
                %b_cnext = arith.addi %b_cw, %off64 : i64
                scf.yield %b_tc, %b_onext, %b_pnext, %b_qnext, %b_cnext : !tile, i64, i64, i64, i64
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
