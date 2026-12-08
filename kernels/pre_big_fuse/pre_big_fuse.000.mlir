// 手写 Ztt v0.6 基线，对应 _mhc_pre_big_fuse 内核。上游 GEMM 的分片结果是输入。
// 固定 mhc_mult=4，N、H、分片数由 memref 传入。RMS/pre/Sinkhorn eps=1e-6，
// post 系数为 2，Sinkhorn 共 10 轮。残差输入和 layer_input 使用 BF16 的 i16 原始位模式。
!tile = !llvm.target<"riscv.ztt.matrix", f32, 4, 4>

module {
  // Sinkhorn 的普通归一化步骤。首轮行归一化有不同的 epsilon 位置，在主函数单独实现。
  func.func private @normalize_axis(%cm: memref<4x4xf32>, %columns: i1, %eps: f32) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %zero = arith.constant 0.0 : f32
    scf.for %i = %c0 to %c4 step %c1 {
      %sum = scf.for %j = %c0 to %c4 step %c1 iter_args(%acc = %zero) -> (f32) {
        %r = arith.select %columns, %j, %i : index
        %c = arith.select %columns, %i, %j : index
        %v = memref.load %cm[%r, %c] : memref<4x4xf32>
        %next = arith.addf %acc, %v : f32
        scf.yield %next : f32
      }
      %den = arith.addf %sum, %eps : f32
      scf.for %j = %c0 to %c4 step %c1 {
        %r = arith.select %columns, %j, %i : index
        %c = arith.select %columns, %i, %j : index
        %v = memref.load %cm[%r, %c] : memref<4x4xf32>
        %q = arith.divf %v, %den : f32
        memref.store %q, %cm[%r, %c] : memref<4x4xf32>
      }
    }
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
    %c10 = arith.constant 10 : index
    %z = arith.constant 0.0 : f32
    %one = arith.constant 1.0 : f32
    %two = arith.constant 2.0 : f32
    %eps = arith.constant 1.0e-6 : f32
    %i0 = arith.constant 0 : i32
    %i1 = arith.constant 1 : i32
    %mask = arith.constant 1 : i64
    %zero64 = arith.constant 0 : i64
    %desc = arith.constant 540016928 : i64 // FP32，舍入到最近且偶数优先。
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
    %cols = arith.constant true

    // 复用四个栈 tile。最后一块作为乘加输出，comb 组随后原地执行 Sinkhorn。
    %a = memref.alloca() alignment = 64 : memref<4x4xf32>
    %s = memref.alloca() alignment = 64 : memref<4x4xf32>
    %b = memref.alloca() alignment = 64 : memref<4x4xf32>
    %cm = memref.alloca() alignment = 64 : memref<4x4xf32>
    %pre = memref.alloca() : memref<4xf32>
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

    // 只获取一次 AME。所有权失败时返回 1，驱动不会导出输出。
    %owner = ame.acquire %zero64 : (i64) -> i64
    %bit = arith.andi %owner, %mask : i64
    %owned = arith.cmpi ne, %bit, %zero64 : i64
    %status = scf.if %owned -> (i32) {
      scf.for %t = %c0 to %tokens step %c1 {
        // 对应 TileLang 的分片平方和与 rsqrt(S / (4H) + eps)。
        %sumsq = scf.for %split = %c0 to %splits step %c1 iter_args(%acc = %z) -> (f32) {
          %term = memref.load %sq[%split, %t] : memref<?x?xf32>
          %next = arith.addf %acc, %term : f32
          scf.yield %next : f32
        }
        %mean = arith.divf %sumsq, %rms_count_f : f32
        %rms_arg = arith.addf %mean, %eps : f32
        %root = llvm.intr.sqrt(%rms_arg) : (f32) -> f32
        %rms = arith.divf %one, %root : f32
        // pre/post 各使用 tile 的第一行。comb 的 16 列按原始下标铺满一个 tile。
        scf.for %group = %c0 to %c3 step %c1 {
          %factor = memref.load %scale[%group] : memref<3xf32>
          %is_comb = arith.cmpi eq, %group, %c2 : index
          %base = arith.muli %group, %c4 : index
          scf.for %r = %c0 to %c4 step %c1 {
            %first = arith.cmpi eq, %r, %c0 : index
            %active = arith.ori %first, %is_comb : i1
            %row_base = arith.muli %r, %c4 : index
            scf.for %c = %c0 to %c4 step %c1 {
              %v, %weight, %offset = scf.if %active -> (f32, f32, f32) {
                %col_in_group = arith.addi %row_base, %c : index
                %j = arith.addi %base, %col_in_group : index
                %sum = scf.for %split = %c0 to %splits step %c1 iter_args(%acc = %z) -> (f32) {
                  %partial = memref.load %mul[%split, %t, %j] : memref<?x?x24xf32>
                  %next = arith.addf %acc, %partial : f32
                  scf.yield %next : f32
                }
                %normalized = arith.mulf %sum, %rms : f32
                %bias_j = memref.load %bias[%j] : memref<24xf32>
                scf.yield %normalized, %factor, %bias_j : f32, f32, f32
              } else {
                scf.yield %z, %z, %z : f32, f32, f32
              }
              memref.store %v, %a[%r, %c] : memref<4x4xf32>
              memref.store %weight, %s[%r, %c] : memref<4x4xf32>
              memref.store %offset, %b[%r, %c] : memref<4x4xf32>
            }
          }

          // 与 pre_split_mixes 相同的真实 Ztt 路径：配置、三次行主序载入、逐元素乘加、存储。
          %seed = llvm.mlir.undef : !tile
          %cfg = ame.msettyp %seed, %desc : (!tile, i64) -> !tile
          %x = ame.mls.rm %cfg, %ap : (!tile, !llvm.ptr) -> !tile
          %y = ame.mls.rm %cfg, %sp : (!tile, !llvm.ptr) -> !tile
          %bias_tile = ame.mls.rm %cfg, %bp : (!tile, !llvm.ptr) -> !tile
          %product = ame.mmul.ew %cfg, %x, %y : (!tile, !tile, !tile) -> !tile
          %affine = ame.madd.ew %cfg, %product, %bias_tile : (!tile, !tile, !tile) -> !tile
          ame.mss.rm %affine, %cp : (!tile, !llvm.ptr) -> ()

          scf.if %is_comb {
            // Sinkhorn 首轮：稳定行 softmax 后加 epsilon，再做带 epsilon 的列归一化。
            scf.for %r = %c0 to %c4 step %c1 {
              %first_value = memref.load %cm[%r, %c0] : memref<4x4xf32>
              %max = scf.for %c = %c1 to %c4 step %c1 iter_args(%acc = %first_value) -> (f32) {
                %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                %next = arith.maximumf %acc, %v : f32
                scf.yield %next : f32
              }
              %sum = scf.for %c = %c0 to %c4 step %c1 iter_args(%acc = %z) -> (f32) {
                %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                %shifted = arith.subf %v, %max : f32
                %e = math.exp %shifted : f32
                memref.store %e, %cm[%r, %c] : memref<4x4xf32>
                %next = arith.addf %acc, %e : f32
                scf.yield %next : f32
              }
              scf.for %c = %c0 to %c4 step %c1 {
                %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                %q = arith.divf %v, %sum : f32
                %next = arith.addf %q, %eps : f32
                memref.store %next, %cm[%r, %c] : memref<4x4xf32>
              }
            }
            func.call @normalize_axis(%cm, %cols, %eps) : (memref<4x4xf32>, i1, f32) -> ()
            // 剩余九轮按行、列交替归一化。这里的 epsilon 在分母内。
            scf.for %round = %c1 to %c10 step %c1 {
              func.call @normalize_axis(%cm, %rows, %eps) : (memref<4x4xf32>, i1, f32) -> ()
              func.call @normalize_axis(%cm, %cols, %eps) : (memref<4x4xf32>, i1, f32) -> ()
            }
            scf.for %r = %c0 to %c4 step %c1 {
              %row_base = arith.muli %r, %c4 : index
              scf.for %c = %c0 to %c4 step %c1 {
                %j = arith.addi %row_base, %c : index
                %v = memref.load %cm[%r, %c] : memref<4x4xf32>
                memref.store %v, %comb[%t, %j] : memref<?x16xf32>
              }
            }
          } else {
            // 保持原式 exp(-z) 和除法。pre 是内部权重，只有 post 对外写出。
            %is_pre = arith.cmpi eq, %group, %c0 : index
            scf.for %c = %c0 to %c4 step %c1 {
              %v = memref.load %cm[%c0, %c] : memref<4x4xf32>
              %neg = arith.subf %z, %v : f32
              %e = math.exp %neg : f32
              %den = arith.addf %one, %e : f32
              %sigmoid = arith.divf %one, %den : f32
              scf.if %is_pre {
                %p = arith.addf %sigmoid, %eps : f32
                memref.store %p, %pre[%c] : memref<4xf32>
              } else {
                %q = arith.mulf %sigmoid, %two : f32
                memref.store %q, %post[%t, %c] : memref<?x4xf32>
              }
            }
          }
        }

        // 对应 TileLang 的 pre_apply_mix。每个 hidden 列按残差通道顺序累加。
        // hidden 使用真实上界 H，因此没有额外的越界读写或输出填充。
        scf.for %h = %c0 to %hidden step %c1 {
          %sum = scf.for %k = %c0 to %c4 step %c1 iter_args(%acc = %z) -> (f32) {
            %bits = memref.load %residual[%t, %k, %h] : memref<?x4x?xi16>
            %wide = arith.extui %bits : i16 to i32
            %high = arith.shli %wide, %sh16 : i32
            %x = arith.bitcast %high : i32 to f32
            %p = memref.load %pre[%k] : memref<4xf32>
            %product = arith.mulf %p, %x : f32
            %next = arith.addf %acc, %product : f32
            scf.yield %next : f32
          }
          // FP32 → BF16：加 0x7fff 及截断位的最低位，落实最近偶数舍入。
          // NaN 单独保留其类别并置 quiet 位，避免截断后变成无穷。
          %bits = arith.bitcast %sum : f32 to i32
          %mag = arith.andi %bits, %mag_mask : i32
          %nan = arith.cmpi ugt, %mag, %inf_bits : i32
          %upper = arith.shrui %bits, %sh16 : i32
          %lsb = arith.andi %upper, %i1 : i32
          %delta = arith.addi %round_bias, %lsb : i32
          %rounded = arith.addi %bits, %delta : i32
          %rounded_high = arith.shrui %rounded, %sh16 : i32
          %bf = arith.trunci %rounded_high : i32 to i16
          %raw = arith.trunci %upper : i32 to i16
          %qnan = arith.ori %raw, %quiet : i16
          %out = arith.select %nan, %qnan, %bf : i16
          memref.store %out, %layer[%t, %h] : memref<?x?xi16>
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
