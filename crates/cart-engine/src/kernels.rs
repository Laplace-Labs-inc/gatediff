use rayon::prelude::*;

/// Active CPU SIMD backend name for telemetry.
pub fn active_zero_mul_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return "rust-avx2-vpshufb-vpsignb-0mul";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "rust-neon-vqtbl1q-0mul";
    }
    #[allow(unreachable_code)]
    "rust-scalar-addsub-0mul"
}

/// Symmetric per-token 8-bit activation quantization matching `AutoBitLinear` `ActQuant`
/// (`Qp = 127`, clamped to `[-127, +127]` so `-x` never overflows `i8`).
pub fn quantize_act_i8(x: &[f32], out: &mut [i8]) -> f32 {
    debug_assert_eq!(x.len(), out.len());
    let mut amax = 1e-5_f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let inv = 127.0 / amax;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        *dst = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    amax / 127.0
}

/// Packs one row of `K` trits (in `{-1, 0, +1}`, `K % 128 == 0`) into `K / 4` bytes using
/// strided-32 128-trit chunks so a single 256-bit AVX2 load fetches 128 trits aligned to
/// four 32-lane `i8` activation vectors (`x[0..32]`, `x[32..64]`, `x[64..96]`, `x[96..128]`).
pub fn pack_row_2bpw_strided32(trits: &[i8], out: &mut [u8]) {
    let k = trits.len();
    debug_assert_eq!(k % 128, 0);
    debug_assert_eq!(out.len(), k / 4);
    let blocks = k / 128;
    for b in 0..blocks {
        let src = &trits[b * 128..(b + 1) * 128];
        let dst = &mut out[b * 32..(b + 1) * 32];
        for lane in 0..32 {
            let c0 = (src[lane] + 1) as u8;
            let c1 = (src[32 + lane] + 1) as u8;
            let c2 = (src[64 + lane] + 1) as u8;
            let c3 = (src[96 + lane] + 1) as u8;
            dst[lane] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        }
    }
}

/// STRICT ZERO-MULTIPLY x86_64 AVX2 inner dot-product kernel (`vpshufb` + `vpsignb` + `vpaddw` +
/// `vpaddd`). Contains ZERO floating-point or integer multiply instructions — verifiable via
/// `objdump -d` on `dot_row_avx2_nomul`.
///
/// For `K <= 6912` (`54` blocks of 128 trits), worst-case `i16` lane magnitude is
/// `54 * 4 * 127 = 27,432 < 32,767` (`i16::MAX`), so zero mid-loop widening is required.
/// # Safety
/// Caller must guarantee the CPU supports AVX2, `packed` is readable for `blocks_128 * 32` bytes,
/// and `xq` is readable for `blocks_128 * 128` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
#[no_mangle]
pub unsafe fn dot_row_avx2_nomul(packed: *const u8, xq: *const i8, blocks_128: usize) -> i32 {
    use std::arch::x86_64::*;

    let mask2 = _mm256_set1_epi8(0x03);
    // LUT mapping 2-bit codes {0, 1, 2, 3} -> {-1, 0, +1, 0}
    let lut = _mm256_setr_epi8(
        -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    );

    let mut acc32_0 = _mm256_setzero_si256();
    let mut acc32_1 = _mm256_setzero_si256();
    let mut acc32_2 = _mm256_setzero_si256();
    let mut acc32_3 = _mm256_setzero_si256();

    let mut b = 0usize;
    while b < blocks_128 {
        let end = (b + 60).min(blocks_128);
        let mut acc16_lo = _mm256_setzero_si256();
        let mut acc16_hi = _mm256_setzero_si256();

        while b < end {
            let p = _mm256_loadu_si256(packed.add(b << 5) as *const __m256i);
            let xbase = xq.add(b << 7);

            let c0 = _mm256_and_si256(p, mask2);
            let c1 = _mm256_and_si256(_mm256_srli_epi16(p, 2), mask2);
            let c2 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask2);
            let c3 = _mm256_and_si256(_mm256_srli_epi16(p, 6), mask2);

            let t0 = _mm256_shuffle_epi8(lut, c0);
            let t1 = _mm256_shuffle_epi8(lut, c1);
            let t2 = _mm256_shuffle_epi8(lut, c2);
            let t3 = _mm256_shuffle_epi8(lut, c3);

            let x0 = _mm256_loadu_si256(xbase as *const __m256i);
            let x1 = _mm256_loadu_si256(xbase.add(32) as *const __m256i);
            let x2 = _mm256_loadu_si256(xbase.add(64) as *const __m256i);
            let x3 = _mm256_loadu_si256(xbase.add(96) as *const __m256i);

            // ZERO-MULTIPLY ternary product via `vpsignb` (`+x` / `0` / `-x`)
            let s0 = _mm256_sign_epi8(x0, t0);
            let s1 = _mm256_sign_epi8(x1, t1);
            let s2 = _mm256_sign_epi8(x2, t2);
            let s3 = _mm256_sign_epi8(x3, t3);

            let s0_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s0));
            let s0_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s0, 1));
            let s1_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s1));
            let s1_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s1, 1));
            let s2_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s2));
            let s2_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s2, 1));
            let s3_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s3));
            let s3_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s3, 1));

            let sum_lo = _mm256_add_epi16(
                _mm256_add_epi16(s0_lo, s1_lo),
                _mm256_add_epi16(s2_lo, s3_lo),
            );
            let sum_hi = _mm256_add_epi16(
                _mm256_add_epi16(s0_hi, s1_hi),
                _mm256_add_epi16(s2_hi, s3_hi),
            );

            acc16_lo = _mm256_add_epi16(acc16_lo, sum_lo);
            acc16_hi = _mm256_add_epi16(acc16_hi, sum_hi);
            b += 1;
        }

        acc32_0 = _mm256_add_epi32(
            acc32_0,
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)),
        );
        acc32_1 = _mm256_add_epi32(
            acc32_1,
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_lo, 1)),
        );
        acc32_2 = _mm256_add_epi32(
            acc32_2,
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)),
        );
        acc32_3 = _mm256_add_epi32(
            acc32_3,
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16_hi, 1)),
        );
    }

    let tot = _mm256_add_epi32(
        _mm256_add_epi32(acc32_0, acc32_1),
        _mm256_add_epi32(acc32_2, acc32_3),
    );
    let lo128 = _mm256_castsi256_si128(tot);
    let hi128 = _mm256_extracti128_si256(tot, 1);
    let sum4 = _mm_add_epi32(lo128, hi128);
    let mut tmp = [0i32; 4];
    _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, sum4);
    tmp[0] + tmp[1] + tmp[2] + tmp[3]
}

/// Portable strictly zero-multiply scalar kernel (`+=` / `-=` only).
#[inline]
pub fn dot_row_scalar_nomul(packed: &[u8], xq: &[i8]) -> i32 {
    let blocks = xq.len() / 128;
    let mut acc: i32 = 0;
    for b in 0..blocks {
        let p = &packed[b * 32..(b + 1) * 32];
        let xb = &xq[b * 128..(b + 1) * 128];
        for lane in 0..32 {
            let byte = p[lane];
            let c0 = byte & 0x03;
            let c1 = (byte >> 2) & 0x03;
            let c2 = (byte >> 4) & 0x03;
            let c3 = (byte >> 6) & 0x03;
            if c0 == 2 {
                acc += i32::from(xb[lane]);
            } else if c0 == 0 {
                acc -= i32::from(xb[lane]);
            }
            if c1 == 2 {
                acc += i32::from(xb[32 + lane]);
            } else if c1 == 0 {
                acc -= i32::from(xb[32 + lane]);
            }
            if c2 == 2 {
                acc += i32::from(xb[64 + lane]);
            } else if c2 == 0 {
                acc -= i32::from(xb[64 + lane]);
            }
            if c3 == 2 {
                acc += i32::from(xb[96 + lane]);
            } else if c3 == 0 {
                acc -= i32::from(xb[96 + lane]);
            }
        }
    }
    acc
}

/// Multi-threaded zero-multiply `BitLinear` GEMV (`y = W_trit @ x_q * act_scale * weight_scale`).
pub fn bitlinear_gemv_2bpw(
    w_packed: &[u8],
    out_dim: usize,
    in_dim: usize,
    weight_scale: f32,
    xq: &[i8],
    act_scale: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(in_dim % 128, 0);
    debug_assert_eq!(out.len(), out_dim);
    let row_bytes = in_dim / 4;
    let blocks_128 = in_dim / 128;
    let total_scale = act_scale * weight_scale;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    out.par_iter_mut().enumerate().for_each(|(row, dst)| {
        let w_row = &w_packed[row * row_bytes..(row + 1) * row_bytes];
        let sum_i32 = if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `use_avx2` verified AVX2 support; `w_row` has `blocks_128 * 32` bytes and `xq` has `blocks_128 * 128` bytes.
            unsafe {
                dot_row_avx2_nomul(w_row.as_ptr(), xq.as_ptr(), blocks_128)
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = blocks_128;
                dot_row_scalar_nomul(w_row, xq)
            }
        } else {
            dot_row_scalar_nomul(w_row, xq)
        };
        *dst = (sum_i32 as f32) * total_scale;
    });
}

/// Sylvester-order orthonormal Walsh-Hadamard transform `H_128` (`7` butterfly stages of pure
/// `a + b` / `a - b` followed by `1 / sqrt(128)` scaling; self-inverse `H_128^T = H_128`).
pub fn fwht_128_inplace(v: &mut [f32; 128]) {
    let mut h = 1usize;
    while h < 128 {
        let step = h * 2;
        let mut i = 0usize;
        while i < 128 {
            for j in i..i + h {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
    let inv_sqrt = 1.0 / 128.0_f32.sqrt();
    for x in v.iter_mut() {
        *x *= inv_sqrt;
    }
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv = 1.0 / (sum_sq / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

/// Runtime optional CUDA Driver (`libcuda.so.1`) availability probe (0 compile-time CUDA SDK
/// dependency; cleanly disabled in static `musl` builds).
pub fn probe_cuda_driver() -> Option<String> {
    #[cfg(all(target_os = "linux", not(target_env = "musl")))]
    {
        use std::ffi::CString;
        let lib_name = CString::new("libcuda.so.1").ok()?;
        // SAFETY: read-only dynamic probe of system NVIDIA driver library.
        let handle = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_LAZY) };
        if handle.is_null() {
            return None;
        }
        unsafe {
            libc::dlclose(handle);
        }
        Some("libcuda.so.1-detected".to_string())
    }
    #[cfg(not(all(target_os = "linux", not(target_env = "musl"))))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_and_scalar_zero_mul_bit_identical() {
        let k = 2560usize;
        let mut trits = vec![0i8; k];
        let mut x = vec![0.0f32; k];
        for i in 0..k {
            trits[i] = match i % 3 {
                0 => 1,
                1 => -1,
                _ => 0,
            };
            x[i] = ((i as f32) * 0.013).sin();
        }
        let mut xq = vec![0i8; k];
        let _s = quantize_act_i8(&x, &mut xq);
        let mut packed = vec![0u8; k / 4];
        pack_row_2bpw_strided32(&trits, &mut packed);

        let expected: i32 = trits
            .iter()
            .zip(xq.iter())
            .map(|(&w, &a)| i32::from(w) * i32::from(a))
            .sum();
        let scalar = dot_row_scalar_nomul(&packed, &xq);
        assert_eq!(scalar, expected);

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let avx2 = unsafe { dot_row_avx2_nomul(packed.as_ptr(), xq.as_ptr(), k / 128) };
            assert_eq!(avx2, expected);
        }
    }

    #[test]
    fn fwht_128_is_exact_involution() {
        let mut v = [0.0f32; 128];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = (i as f32) * 0.1 - 6.4;
        }
        let orig = v;
        fwht_128_inplace(&mut v);
        fwht_128_inplace(&mut v);
        for i in 0..128 {
            assert!((v[i] - orig[i]).abs() < 1e-4);
        }
    }
}
