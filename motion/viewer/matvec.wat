;; 模型的矩阵 × 向量（WASM SIMD）。权重 8 位整数（和模型文件里存的一样，不还原成浮点），输入向量量化成 16 位整数，
;; 32 位整数累加，最后乘 行比例 × 输入比例 还原成浮点。每行补零到 16 的倍数。
;;   mvq(w, rows, cp, x, out, sc, xs)：out[r] = Σc w[r·cp + c] · x[c] · sc[r] · xs
;;     w：int8[rows·cp]，cp 是补齐后的列数；x：int16[cp]（补齐部分为 0）；out、sc：float32[rows]
;; 一次算两行（共用同一段输入，少读一半输入）；行数是奇数时最后一行单独算。
(module
  (memory (export "mem") 1)
  (func $hsum (param $v v128) (result i32)
    (i32.add
      (i32.add (i32x4.extract_lane 0 (local.get $v)) (i32x4.extract_lane 1 (local.get $v)))
      (i32.add (i32x4.extract_lane 2 (local.get $v)) (i32x4.extract_lane 3 (local.get $v)))))
  (func (export "mvq") (param $w i32) (param $rows i32) (param $cp i32) (param $x i32) (param $out i32) (param $sc i32) (param $xs f32)
    (local $r i32) (local $c i32) (local $xp i32) (local $w2 i32)
    (local $a v128) (local $b v128) (local $xl v128) (local $xh v128) (local $wv v128)
    (block $done
      ;; 两行一组
      (loop $pair
        (br_if $done (i32.gt_u (i32.add (local.get $r) (i32.const 2)) (local.get $rows)))
        (local.set $a (v128.const i32x4 0 0 0 0)) (local.set $b (v128.const i32x4 0 0 0 0))
        (local.set $c (i32.const 0)) (local.set $xp (local.get $x))
        (local.set $w2 (i32.add (local.get $w) (local.get $cp)))
        (loop $col
          (local.set $xl (v128.load (local.get $xp)))
          (local.set $xh (v128.load offset=16 (local.get $xp)))
          (local.set $wv (v128.load (local.get $w)))
          (local.set $a (i32x4.add (local.get $a) (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $wv)) (local.get $xl))))
          (local.set $a (i32x4.add (local.get $a) (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $wv)) (local.get $xh))))
          (local.set $wv (v128.load (local.get $w2)))
          (local.set $b (i32x4.add (local.get $b) (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $wv)) (local.get $xl))))
          (local.set $b (i32x4.add (local.get $b) (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $wv)) (local.get $xh))))
          (local.set $w (i32.add (local.get $w) (i32.const 16)))
          (local.set $w2 (i32.add (local.get $w2) (i32.const 16)))
          (local.set $xp (i32.add (local.get $xp) (i32.const 32)))
          (br_if $col (i32.lt_u (local.tee $c (i32.add (local.get $c) (i32.const 16))) (local.get $cp))))
        (f32.store (local.get $out)
          (f32.mul (f32.mul (f32.convert_i32_s (call $hsum (local.get $a))) (f32.load (local.get $sc))) (local.get $xs)))
        (f32.store offset=4 (local.get $out)
          (f32.mul (f32.mul (f32.convert_i32_s (call $hsum (local.get $b))) (f32.load offset=4 (local.get $sc))) (local.get $xs)))
        (local.set $w (local.get $w2))                    ;; 跳过第二行
        (local.set $out (i32.add (local.get $out) (i32.const 8)))
        (local.set $sc (i32.add (local.get $sc) (i32.const 8)))
        (local.set $r (i32.add (local.get $r) (i32.const 2)))
        (br $pair)))
    ;; 剩下的一行
    (if (i32.lt_u (local.get $r) (local.get $rows))
      (then
        (local.set $a (v128.const i32x4 0 0 0 0))
        (local.set $c (i32.const 0)) (local.set $xp (local.get $x))
        (loop $col1
          (local.set $wv (v128.load (local.get $w)))
          (local.set $a (i32x4.add (local.get $a) (i32x4.dot_i16x8_s (i16x8.extend_low_i8x16_s (local.get $wv)) (v128.load (local.get $xp)))))
          (local.set $a (i32x4.add (local.get $a) (i32x4.dot_i16x8_s (i16x8.extend_high_i8x16_s (local.get $wv)) (v128.load offset=16 (local.get $xp)))))
          (local.set $w (i32.add (local.get $w) (i32.const 16)))
          (local.set $xp (i32.add (local.get $xp) (i32.const 32)))
          (br_if $col1 (i32.lt_u (local.tee $c (i32.add (local.get $c) (i32.const 16))) (local.get $cp))))
        (f32.store (local.get $out)
          (f32.mul (f32.mul (f32.convert_i32_s (call $hsum (local.get $a))) (f32.load (local.get $sc))) (local.get $xs)))))))
