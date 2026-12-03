#pragma once

#include "core/Scalar.cuh"
#include "core/Vector.cuh"
#include "core/Reduction.cuh"
#include "core/DeviceOps.cuh"

namespace cs  = core::Scalar;
namespace csc = core::Scalar::CuScalar;

// ===== MeltKV in-kernel profiling counters (unpack / index-decode timing) =====
// Accumulated across thread-blocks of flash_decoding_split_kernel via clock64().
// g_unpack_cycles : cycles spent on (load packed key codes + bit-unpack + LUT index decode)
// g_total_cycles  : total cycles of the split kernel body
// fraction = g_unpack_cycles / g_total_cycles  (read on host via cudaMemcpyFromSymbol)
__device__ unsigned long long g_unpack_cycles = 0ULL;
__device__ unsigned long long g_total_cycles  = 0ULL;
__device__ unsigned long long g_unpack_blocks = 0ULL;

// template
// <
// 	typename cuscalar_t, 
// 	typename code_t,
// 	int Ns, // number of splits along the nk dimension
// 	int Lt, // number of key_codes and value_codes inside a tile.
// 	int d,
// 	int M,
// 	int C6,
// 	int C10
// >
// __global__ void flash_decoding_split_kernel
// (
// 	const cuscalar_t * __restrict__ ad_lut_low, // shaped (bs, nh, M/2, C6)
// 	const cuscalar_t * __restrict__ ad_lut_high, // shaped (bs, nh, M/2, C10)
// 	const uint16_t * __restrict__ key_codes, // shaped (bs, nh_k, nk, M)
// 	const uint8_t * __restrict__ value_codes, // shaped (bs, nh_k, nk, M)
// 	const cuscalar_t * __restrict__ value_cents, // shaped (M, C, d_m)
// 	cuscalar_t * __restrict__ out, // shaped (bs, nh, Ns+1, d)
// 	cuscalar_t * __restrict__ lse, // shaped (bs, nh, Ns+1)
// 	const int bs,
// 	const int nh,
// 	const int nh_k,
// 	const int nk,
// 	const int Ls // number of key_codes and value_codes inside a split.
// )
// {
// 	using v16_t = typename core::Vector::VectorType<16>::type; // 16 bytes

// 	const int b = blockIdx.x;
// 	const int h = blockIdx.y;
// 	const int sid = blockIdx.z;
// 	const int tid = threadIdx.x;
// 	const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrt(d));
// 	//constexpr int n_warps = d / 32;
// 	const int hk = h / (nh / nh_k);

//     __shared__ cuscalar_t S[Lt]; 
// 	__shared__ cuscalar_t S_perm[Lt]; // 2번 reorder용 추가.
// 	__shared__ cuscalar_t prev_rowmax;
// 	__shared__ cuscalar_t rowmax;
// 	__shared__ cuscalar_t prev_sum_exp;
// 	__shared__ cuscalar_t sum_exp;
// 	__shared__ cuscalar_t online_scale;

// 	__shared__ cuscalar_t output[d];
	
// 	// __shared__ __align__(16) uint16_t local_codes_uint16[Lt*M];  // original code
// 	__shared__ __align__(16) uint16_t local_codes_uint16[Lt*M + 1]; // 잠시 수정!
// 	__shared__ __align__(16) uint8_t local_codes_uint8[Lt*M]; 

// 	if (tid == blockDim.x - 1) {
// 		prev_rowmax  = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
// 		prev_sum_exp = cs::to_cuscalar<cuscalar_t>(0.0f);
// 		rowmax       = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
// 		sum_exp      = cs::to_cuscalar<cuscalar_t>(0.0f);
// 	}

//     core::DeviceOps::block_fill_zero<cuscalar_t>(output, d, blockDim.x, tid);
//     __syncthreads();


// 	const int split_j_start = sid * Ls;
// 	const int split_j_end = min((sid + 1) * Ls, nk);
// 	uint16_t code16 = 0;	//code_t key_code = 0; 대신

//     //const int lut_offset = b * (nh*M*C) + h * (M*C);
// 	//int local_lut_offset = 0;

//     v16_t key_code_batch;


	
// 	// original code
//     // for (int tile_j_start=split_j_start; tile_j_start<split_j_end; tile_j_start+=Lt) {

// 	// 잠시 수정!
// 	for (int tile_j_start = split_j_start; tile_j_start < nk; tile_j_start += Lt) {
//     	if (tile_j_start >= split_j_end) break;


// 		// original code
// 		const int tile_j_end = min(tile_j_start + Lt, split_j_end);
// 		const int tile_j_len = tile_j_end - tile_j_start; // <= Lt

// 		// // 잠시 수정!
// 		// const int tile_j_end = min(tile_j_start + Lt, nk);
// 		// const int tile_j_len = tile_j_end - tile_j_start;
// 		// // if (tile_j_len * M > 1024) printf("[WARN] too large tile_j_len*M=%d\n", tile_j_len*M);

// 		// original code
// 		core::DeviceOps::block_copy<uint16_t>(local_codes_uint16, key_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M, tile_j_len * M, blockDim.x, tid);

// 		// // 잠시 수정!
// 		// const int max_elems = Lt * M;          // 128 * 16 = 2048
// 		// int copy_elems = tile_j_len * M;
// 		// if (copy_elems >= max_elems) {         // >= 로 바꿔야 안전
// 		// 	// printf("[WARN] Clamp copy_elems %d → %d\n", copy_elems, max_elems - 1);
// 		// 	copy_elems = max_elems - 1;
// 		// }
// 		// if (tile_j_start >= nk) return;
// 		// core::DeviceOps::block_copy<uint16_t>(
// 		// 	local_codes_uint16,
// 		// 	key_codes + b * (nh_k * nk * M) + hk * (nk * M) + tile_j_start * M,
// 		// 	copy_elems,
// 		// 	blockDim.x, tid);

// 		__syncthreads();
// 		// S = scale * q @ KT

// 		// original code
// 		// if (tid < tile_j_len) { 
// 		// 	local_lut_offset = 0;
// 		// 	cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);	

// 		// 	for (int m = 0; m < M / sizeof(v16_t); ++m) {
// 		// 		key_code_batch = reinterpret_cast<v16_t&>(local_codes_uint16[tid * M + m * sizeof(v16_t)]);
// 		// 		local_lut_offset = C * m * sizeof(v16_t);

// 		// 		uint16_t *key_code_batch_ptr = reinterpret_cast<uint16_t*>(&key_code_batch);
// 		// 		for (int i = 0; i < sizeof(v16_t); ++i) {
// 		// 			key_code = key_code_batch_ptr[i];
// 		// 			sim = csc::add<cuscalar_t>()(sim, ad_lut[lut_offset + local_lut_offset + i * C + key_code]);
// 		// 		}
// 		// 	}
// 		// 	S[tid] = csc::mul<cuscalar_t>()(sim, scale);
// 		// } 

// 		// if (b == 0 && h == 0 && tid == 0) {
// 		// 	printf("[DBG] hk=%d  nh=%d nh_k=%d nk=%d M=%d tile_j_start=%d tile_j_len=%d offset=%d\n",
// 		// 		hk, nh, nh_k, nk, M, tile_j_start, tile_j_len,
// 		// 		b*(nh_k*nk*M) + hk*(nk*M) + tile_j_start*M + tile_j_len*M);
// 		// }

// 		// if (b==0 && h==0 && tid==0) {
// 		// 	printf("[DBG] sid=%d split_j_start=%d split_j_end=%d tile_j_start=%d tile_j_end=%d nk=%d\n",
// 		// 		sid, split_j_start, split_j_end, tile_j_start, tile_j_start + tile_j_len, nk);
// 		// }

				
// 		if (tid < tile_j_len) {
// 				cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);

// 				for (int m = 0; m < M / (sizeof(v16_t)/2); ++m) {
// 					key_code_batch = reinterpret_cast<v16_t&>(
// 						local_codes_uint16[tid * M + m * (sizeof(v16_t)/2)]
// 					);
// 					uint16_t *key_code_batch_ptr = reinterpret_cast<uint16_t*>(&key_code_batch);

// 					uint16_t code16 = 0; // 초기화 한번 더 추가해 봄. 
// 					int global_m = 0;
// 					int code_low = 0;
// 					int code_high = 0;

// 					for (int i = 0; i < sizeof(v16_t)/sizeof(uint16_t); ++i) {
// 						const int global_m = m * (sizeof(v16_t)/sizeof(uint16_t)) + i;
// 						const uint16_t code16 = key_code_batch_ptr[i];
// 						const uint16_t code_low  = code16 & 0x3F;
// 						const uint16_t code_high = (code16 >> 6) & 0x3FF;

// 						// if (b==0 && h==0 && tid==0 && global_m==15) {
// 						// 	printf("[DEBUG] idx_low=%d idx_high=%d ad_lut_low_size=%d ad_lut_high_size=%d\n",
// 						// 		b*(nh*(M/2)*C6) + h*((M/2)*C6) + global_m*C6 + code_low,
// 						// 		b*(nh*(M/2)*C10) + h*((M/2)*C10) + (global_m - M/2)*C10 + code_high,
// 						// 		(int)(nh*(M/2)*C6), (int)(nh*(M/2)*C10));
// 						// }

// 						const bool is_low = (global_m < M/2);
// 						const cuscalar_t lut_val =
// 							is_low ?
// 							ad_lut_low[b*(nh*(M/2)*C6) + h*((M/2)*C6) + global_m*C6 + code_low] :
// 							ad_lut_high[b*(nh*(M/2)*C10) + h*((M/2)*C10) + (global_m - M/2)*C10 + code_high];
// 						sim = csc::add<cuscalar_t>()(sim, lut_val);
// 					}
// 				}
// 				S[tid] = csc::mul<cuscalar_t>()(sim, scale);
// 			}
// 		else {
//             S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
//         }
// 		__syncthreads();

//     //     // [수정] branchless reorder 계산식
//     //     if (tid < tile_j_len) {
//     //         int idx = tid % M;
//     //         int m_idx =
//     //             (idx < 8)   ? idx :
//     //             (idx < 16)  ? (idx + 8) :
//     //             (idx < 24)  ? (idx - 8) : idx;
//     //         S_perm[tid] = S[m_idx];
//     //     }

//     //     __syncthreads();
// 	// 	if (tid == 0) {
// 	// 		// reduce S to rowmax
// 	// 		rowmax = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(S_perm, Lt);
// 	// 		rowmax = csc::max<cuscalar_t>()(rowmax, prev_rowmax);
// 	// 		online_scale = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(prev_rowmax, rowmax));
// 	// 		prev_rowmax = rowmax;
// 	// 	}

// 	// 	__syncthreads();
		
// 	// 	S_perm[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S_perm[tid], rowmax));

//     //     core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::mul>(output, output, online_scale, d, blockDim.x, tid);
// 	// 	core::DeviceOps::block_copy<uint8_t>(local_codes_uint8, value_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M, tile_j_len * M, blockDim.x, tid);
// 	// 	__syncthreads();

// 	// 	for (int i=tid; i<d; i+=blockDim.x) {
// 	// 		const int m = i / (d/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to m = 0, 0, 1, 1, ..., M-1, M-1
// 	// 		const int k = i % (d/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to k = 0, 1, 0, 1, ..., 0, 1
// 	// 		cuscalar_t sum = cs::to_cuscalar<cuscalar_t>(0.0f);
// 	// 		for (int j=tile_j_start; j<tile_j_end; ++j) {
// 	// 			const int value_code = static_cast<int>(local_codes_uint8[(j-tile_j_start)*M + m]);
// 	// 			sum = csc::add<cuscalar_t>()(sum, csc::mul<cuscalar_t>()(S_perm[j-tile_j_start], value_cents[m * 256 * (d/M) + value_code * (d/M) + k]));
// 	// 		}
// 	// 		output[i] = csc::add<cuscalar_t>()(output[i], sum);
// 	// 	}
// 	// 	__syncthreads();

// 	// 	// reduce S to sum_exp
// 	// 	if (tid == 0) {
// 	// 		sum_exp = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S_perm, Lt);
// 	// 	}
// 	// 	__syncthreads();

//     //     sum_exp = csc::add<cuscalar_t>()(csc::mul<cuscalar_t>()(online_scale, prev_sum_exp), sum_exp);
//     //     prev_sum_exp = sum_exp;
// 	// }
	
// 		// [수정] branchless reorder 계산식
// 		if (tid < tile_j_len) {
// 			int idx = tid % M;
// 			int m_idx =
// 				(idx < 8)   ? idx :
// 				(idx < 16)  ? (idx + 8) :
// 				(idx < 24)  ? (idx - 8) : idx;
// 			S_perm[tid] = S[m_idx];
// 		} else {
// 			// 미사용 슬롯은 -inf로 채워서 max/reduce에 영향 없게
// 			S_perm[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
// 		}
// 		__syncthreads();

// 		// ---- rowmax / online_scale 갱신 (tile_j_len만 고려) ----
// 		if (tid == 0) {
// 			rowmax = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(S_perm, tile_j_len);
// 			// 온라인 소프트맥스: 누적 rowmax 반영
// 			rowmax = csc::max<cuscalar_t>()(rowmax, prev_rowmax);
// 			online_scale = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(prev_rowmax, rowmax));
// 			prev_rowmax  = rowmax;
// 		}
// 		__syncthreads();

// 		// ---- exp( S - rowmax ) 계산 ----
// 		if (tid < tile_j_len) {
// 			S_perm[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S_perm[tid], rowmax));
// 		} else {
// 			// exp(-inf) = 0 과 동치
// 			S_perm[tid] = cs::to_cuscalar<cuscalar_t>(0.0f);
// 		}
// 		__syncthreads();

// 		// ---- 이전 타일 누적분에 online_scale 적용 ----
// 		core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::mul>(output, output, online_scale, d, blockDim.x, tid);

// 		// value_codes 로컬 캐시
// 		core::DeviceOps::block_copy<uint8_t>(
// 			local_codes_uint8,
// 			value_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M,
// 			tile_j_len * M,
// 			blockDim.x, tid
// 		);
// 		__syncthreads();

// 		// ---- 값 합성 (S_perm 사용) ----
// 		for (int i = tid; i < d; i += blockDim.x) {
// 			const int m = i / (d / M);
// 			const int k = i % (d / M);
// 			cuscalar_t sum = cs::to_cuscalar<cuscalar_t>(0.0f);

// 			// j: 글로벌 토큰 index, S_perm 인덱스는 (j - tile_j_start)
// 			for (int j = tile_j_start; j < tile_j_end; ++j) {
// 				const int local_j = j - tile_j_start;              // [0, tile_j_len)
// 				const int value_code = static_cast<int>(local_codes_uint8[local_j * M + m]);
// 				// NOTE: value_cents의 코드북 크기가 256이 아닐 수 있으면 하드코딩을 치우고 상수를 전달하세요.
// 				sum = csc::add<cuscalar_t>()(
// 						sum,
// 						csc::mul<cuscalar_t>()(
// 							S_perm[local_j],
// 							value_cents[m * 256 * (d / M) + value_code * (d / M) + k]
// 						)
// 				);
// 			}
// 			output[i] = csc::add<cuscalar_t>()(output[i], sum);
// 		}
// 		__syncthreads();

// 		// ---- 이번 타일의 sum_exp 타일 합산 ----
// 		if (tid == 0) {
// 			cuscalar_t tile_sum_exp = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S_perm, tile_j_len);
// 			// 온라인 소프트맥스 누적: scale*prev + tile
// 			sum_exp      = csc::add<cuscalar_t>()(csc::mul<cuscalar_t>()(online_scale, prev_sum_exp), tile_sum_exp);
// 			prev_sum_exp = sum_exp;
// 		}
// 		__syncthreads();
// 	}

// 	const int out_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d) + sid * d;
// 	core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::div>(out + out_offset, output, sum_exp, d, blockDim.x, tid);
//     if (tid == 0) {
// 		lse[b * (nh*(Ns+1)) + h * (Ns+1) + sid] = csc::add<cuscalar_t>()(csc::log<cuscalar_t>()(sum_exp), rowmax);
// 	}

// 	// const int out_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d) + sid * d;
// 	// // sum_exp 가드 (0 또는 NaN 방지)
// 	// // 커널 파일 상단 어딘가에(템플릿들과 같은 네임스페이스)
// 	// const cuscalar_t eps   = cs::to_cuscalar<cuscalar_t>(1e-20f);
// 	// const cuscalar_t denom = csc::max<cuscalar_t>()(sum_exp, eps);

// 	// core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::div>(
// 	// 	out + out_offset, output, denom, d, blockDim.x, tid
// 	// );
// 	// if (tid == 0) {
// 	// 	const cuscalar_t log_denom = csc::log<cuscalar_t>()(denom);
// 	// 	lse[b * (nh*(Ns+1)) + h * (Ns+1) + sid] =
// 	// 		csc::add<cuscalar_t>()(log_denom, rowmax);  // <-- 여기!
// 	// }



// 	}



template
<
	typename cuscalar_t, 
	typename code_t,
	int Ns, // number of splits along the nk dimension
	int Lt, // number of key_codes and value_codes inside a tile.
	int d,
	int M,
	int C6,
	int C10
>
__global__ void flash_decoding_split_kernel
(
	const cuscalar_t * __restrict__ ad_lut_low, // shaped (bs, nh, M/2, C6)
	const cuscalar_t * __restrict__ ad_lut_high, // shaped (bs, nh, M/2, C10)
	const uint16_t * __restrict__ key_codes, // shaped (bs, nh_k, nk, M)
	const uint8_t * __restrict__ value_codes, // shaped (bs, nh_k, nk, M)
	const cuscalar_t * __restrict__ value_cents, // shaped (M, C, d_m)
	cuscalar_t * __restrict__ out, // shaped (bs, nh, Ns+1, d)
	cuscalar_t * __restrict__ lse, // shaped (bs, nh, Ns+1)
	const int bs,
	const int nh,
	const int nh_k,
	const int nk,
	const int Ls // number of key_codes and value_codes inside a split.
)
{
	using v16_t = typename core::Vector::VectorType<16>::type; // 16 bytes

	const int b = blockIdx.x;
	const int h = blockIdx.y;
	const int sid = blockIdx.z;
	const int tid = threadIdx.x;
	const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrt(d));
	//constexpr int n_warps = d / 32;
	const int hk = h / (nh / nh_k);

    __shared__ cuscalar_t S[Lt]; 
	__shared__ cuscalar_t S_perm[Lt]; // 2번 reorder용 추가.
	__shared__ cuscalar_t prev_rowmax;
	__shared__ cuscalar_t rowmax;
	__shared__ cuscalar_t prev_sum_exp;
	__shared__ cuscalar_t sum_exp;
	__shared__ cuscalar_t online_scale;

	__shared__ cuscalar_t output[d];
	
	// __shared__ __align__(16) uint16_t local_codes_uint16[Lt*M];  // original code
	__shared__ __align__(16) uint16_t local_codes_uint16[Lt*M + 1]; // 잠시 수정!
	__shared__ __align__(16) uint8_t local_codes_uint8[Lt*M]; 

	if (tid == blockDim.x - 1) {
		prev_rowmax  = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		prev_sum_exp = cs::to_cuscalar<cuscalar_t>(0.0f);
		rowmax       = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		sum_exp      = cs::to_cuscalar<cuscalar_t>(0.0f);
	}

    core::DeviceOps::block_fill_zero<cuscalar_t>(output, d, blockDim.x, tid);
    __syncthreads();
	const int split_j_start = sid * Ls;
	const int split_j_end = min((sid + 1) * Ls, nk);
	uint16_t code16 = 0;	//code_t key_code = 0; 대신

    v16_t key_code_batch;

	// --- MeltKV profiling: kernel-wide and unpack-region clock64() accumulators ---
	long long _k_start = clock64();
	unsigned long long _unpack_cyc = 0ULL;
	// 잠시 수정!
	for (int tile_j_start = split_j_start; tile_j_start < nk; tile_j_start += Lt) {
    	if (tile_j_start >= split_j_end) break;
		const int tile_j_end = min(tile_j_start + Lt, split_j_end);
		const int tile_j_len = tile_j_end - tile_j_start; // <= Lt
		
		
		constexpr int MK = M / 2;   // 16, packed 칸 수

		// --- MeltKV profiling: start of unpack / index-decode region ---
		long long _u0 = 0;
		if (tid == 0) _u0 = clock64();

		// === key_codes 복사: M → MK ===
		core::DeviceOps::block_copy<uint16_t>(
			local_codes_uint16,
			key_codes + b*(nh_k*nk*MK) + hk*(nk*MK) + tile_j_start*MK,
			tile_j_len * MK,
			blockDim.x, tid);
		__syncthreads();

		// === LUT 합산: 칸 i가 low LUT[i] + high LUT[i] 둘 다 기여 ===
		if (tid < tile_j_len) {
			cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);
			for (int m = 0; m < MK / (sizeof(v16_t)/2); ++m) {
				v16_t batch = reinterpret_cast<v16_t&>(
					local_codes_uint16[tid * MK + m*(sizeof(v16_t)/2)]);
				uint16_t *ptr = reinterpret_cast<uint16_t*>(&batch);
				for (int i = 0; i < sizeof(v16_t)/sizeof(uint16_t); ++i) {
					const int pm = m*(sizeof(v16_t)/sizeof(uint16_t)) + i;  // 칸 0..15
					const uint16_t code16    = ptr[i];
					const uint16_t code_low  = code16 & 0x3F;
					const uint16_t code_high = (code16 >> 6) & 0x3FF;
					sim = csc::add<cuscalar_t>()(sim,
						ad_lut_low [b*(nh*MK*C6 ) + h*(MK*C6 ) + pm*C6  + code_low ]);
					sim = csc::add<cuscalar_t>()(sim,
						ad_lut_high[b*(nh*MK*C10) + h*(MK*C10) + pm*C10 + code_high]);
				}
			}
			S[tid] = csc::mul<cuscalar_t>()(sim, scale);
		} else {
			S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		}
		// --- MeltKV profiling: end of unpack / index-decode region ---
		if (tid == 0) _unpack_cyc += (unsigned long long)(clock64() - _u0);
		__syncthreads();

		// === S_perm 제거, S 직접 사용 ===
		if (tid == 0) {
			rowmax = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(S, tile_j_len);
			rowmax = csc::max<cuscalar_t>()(rowmax, prev_rowmax);
			online_scale = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(prev_rowmax, rowmax));
			prev_rowmax = rowmax;
		}
		__syncthreads();

		if (tid < tile_j_len) {
			S[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S[tid], rowmax));
		} else {
			S[tid] = cs::to_cuscalar<cuscalar_t>(0.0f);
		}
		__syncthreads();

		core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::mul>(output, output, online_scale, d, blockDim.x, tid);

		// === value: M=32 그대로 ===
		core::DeviceOps::block_copy<uint8_t>(local_codes_uint8,
			value_codes + b*(nh_k*nk*M) + hk*(nk*M) + tile_j_start*M, tile_j_len*M, blockDim.x, tid);
		__syncthreads();

		for (int i = tid; i < d; i += blockDim.x) {
			const int m = i / (d / M);
			const int k = i % (d / M);
			cuscalar_t sum = cs::to_cuscalar<cuscalar_t>(0.0f);
			for (int j = tile_j_start; j < tile_j_end; ++j) {
				const int local_j = j - tile_j_start;
				const int value_code = static_cast<int>(local_codes_uint8[local_j * M + m]);
				sum = csc::add<cuscalar_t>()(sum,
					csc::mul<cuscalar_t>()(S[local_j], value_cents[m*256*(d/M) + value_code*(d/M) + k]));
			}
			output[i] = csc::add<cuscalar_t>()(output[i], sum);
		}
		__syncthreads();

		if (tid == 0) {
			cuscalar_t tile_sum_exp = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S, tile_j_len);
			sum_exp = csc::add<cuscalar_t>()(csc::mul<cuscalar_t>()(online_scale, prev_sum_exp), tile_sum_exp);
			prev_sum_exp = sum_exp;
		}
		__syncthreads();		

		// (profiling region for this tile ends above, before the first __syncthreads)
		// original code
		// core::DeviceOps::block_copy<uint16_t>(local_codes_uint16, key_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M, tile_j_len * M, blockDim.x, tid);
		// __syncthreads();				
		// if (tid < tile_j_len) {
		// 		cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);

		// 		for (int m = 0; m < M / (sizeof(v16_t)/2); ++m) {
		// 			key_code_batch = reinterpret_cast<v16_t&>(
		// 				local_codes_uint16[tid * M + m * (sizeof(v16_t)/2)]
		// 			);
		// 			uint16_t *key_code_batch_ptr = reinterpret_cast<uint16_t*>(&key_code_batch);

		// 			uint16_t code16 = 0; // 초기화 한번 더 추가해 봄. 
		// 			int global_m = 0;
		// 			int code_low = 0;
		// 			int code_high = 0;

		// 			for (int i = 0; i < sizeof(v16_t)/sizeof(uint16_t); ++i) {
		// 				const int global_m = m * (sizeof(v16_t)/sizeof(uint16_t)) + i;
		// 				const uint16_t code16 = key_code_batch_ptr[i];
		// 				const uint16_t code_low  = code16 & 0x3F;
		// 				const uint16_t code_high = (code16 >> 6) & 0x3FF;
		// 				const bool is_low = (global_m < M/2);
		// 				const cuscalar_t lut_val =
		// 					is_low ?
		// 					ad_lut_low[b*(nh*(M/2)*C6) + h*((M/2)*C6) + global_m*C6 + code_low] :
		// 					ad_lut_high[b*(nh*(M/2)*C10) + h*((M/2)*C10) + (global_m - M/2)*C10 + code_high];
		// 				sim = csc::add<cuscalar_t>()(sim, lut_val);
		// 			}
		// 		}
		// 		S[tid] = csc::mul<cuscalar_t>()(sim, scale);
		// 	}
		// else {
        //     S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
        // }
		// __syncthreads();
	
		// // [수정] branchless reorder 계산식
		// if (tid < tile_j_len) {
		// 	int idx = tid % M;
		// 	int m_idx =
		// 		(idx < 8)   ? idx :
		// 		(idx < 16)  ? (idx + 8) :
		// 		(idx < 24)  ? (idx - 8) : idx;
		// 	S_perm[tid] = S[m_idx];
		// } else {
		// 	// 미사용 슬롯은 -inf로 채워서 max/reduce에 영향 없게
		// 	S_perm[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		// }
		// __syncthreads();

		// // ---- rowmax / online_scale 갱신 (tile_j_len만 고려) ----
		// if (tid == 0) {
		// 	rowmax = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(S_perm, tile_j_len);
		// 	// 온라인 소프트맥스: 누적 rowmax 반영
		// 	rowmax = csc::max<cuscalar_t>()(rowmax, prev_rowmax);
		// 	online_scale = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(prev_rowmax, rowmax));
		// 	prev_rowmax  = rowmax;
		// }
		// __syncthreads();

		// // ---- exp( S - rowmax ) 계산 ----
		// if (tid < tile_j_len) {
		// 	S_perm[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S_perm[tid], rowmax));
		// } else {
		// 	// exp(-inf) = 0 과 동치
		// 	S_perm[tid] = cs::to_cuscalar<cuscalar_t>(0.0f);
		// }
		// __syncthreads();

		// // ---- 이전 타일 누적분에 online_scale 적용 ----
		// core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::mul>(output, output, online_scale, d, blockDim.x, tid);

		// // value_codes 로컬 캐시
		// core::DeviceOps::block_copy<uint8_t>(
		// 	local_codes_uint8,
		// 	value_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M,
		// 	tile_j_len * M,
		// 	blockDim.x, tid
		// );
		// __syncthreads();

		// // ---- 값 합성 (S_perm 사용) ----
		// for (int i = tid; i < d; i += blockDim.x) {
		// 	const int m = i / (d / M);
		// 	const int k = i % (d / M);
		// 	cuscalar_t sum = cs::to_cuscalar<cuscalar_t>(0.0f);

		// 	// j: 글로벌 토큰 index, S_perm 인덱스는 (j - tile_j_start)
		// 	for (int j = tile_j_start; j < tile_j_end; ++j) {
		// 		const int local_j = j - tile_j_start;              // [0, tile_j_len)
		// 		const int value_code = static_cast<int>(local_codes_uint8[local_j * M + m]);
		// 		// NOTE: value_cents의 코드북 크기가 256이 아닐 수 있으면 하드코딩을 치우고 상수를 전달하세요.
		// 		sum = csc::add<cuscalar_t>()(
		// 				sum,
		// 				csc::mul<cuscalar_t>()(
		// 					S_perm[local_j],
		// 					value_cents[m * 256 * (d / M) + value_code * (d / M) + k]
		// 				)
		// 		);
		// 	}
		// 	output[i] = csc::add<cuscalar_t>()(output[i], sum);
		// }
		// __syncthreads();

		// // ---- 이번 타일의 sum_exp 타일 합산 ----
		// if (tid == 0) {
		// 	cuscalar_t tile_sum_exp = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S_perm, tile_j_len);
		// 	// 온라인 소프트맥스 누적: scale*prev + tile
		// 	sum_exp      = csc::add<cuscalar_t>()(csc::mul<cuscalar_t>()(online_scale, prev_sum_exp), tile_sum_exp);
		// 	prev_sum_exp = sum_exp;
		// }
		// __syncthreads();
	}

	// --- MeltKV profiling: accumulate this block's unpack & total cycles ---
	if (tid == 0) {
		long long _k_end = clock64();
		atomicAdd(&g_unpack_cycles, _unpack_cyc);
		atomicAdd(&g_total_cycles, (unsigned long long)(_k_end - _k_start));
		atomicAdd(&g_unpack_blocks, 1ULL);
	}

	const int out_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d) + sid * d;
	core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::div>(out + out_offset, output, sum_exp, d, blockDim.x, tid);
    if (tid == 0) {
		lse[b * (nh*(Ns+1)) + h * (Ns+1) + sid] = csc::add<cuscalar_t>()(csc::log<cuscalar_t>()(sum_exp), rowmax);
	}
}

template
<
	typename cuscalar_t,
	int Ns,
	int Lt,
	int d
>
__global__ void flash_decoding_residual_kernel
(
	const cuscalar_t * __restrict__ query, // shaped (bs, nh, 1, d)
	const cuscalar_t * __restrict__ key, // shaped (bs, nh_k, Lt, d)
	const cuscalar_t * __restrict__ value, // shaped (bs, nh_k, Lt, d)
	const int r, // residual length, 0 < r <= Lt
	cuscalar_t * __restrict__ out, // shaped (bs, nh, Ns+1, d)
	cuscalar_t * __restrict__ lse, // shaped (bs, nh, Ns+1)
	const int bs,
	const int nh,
	const int nh_k
)
{
	/** 
	 * kernel launch info:
	 * grid sized (bs, nh)
	 * block sized (d, 1, 1)
	*/

	static_assert(Lt == d); // in practice Lt=d is the most performant choice
	static_assert(Lt == 64 || Lt == 128);

	const int b = blockIdx.x;
	const int h = blockIdx.y;
	const int tid = threadIdx.x;
	const int hk = h / (nh / nh_k); // GQA

	const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrt(d));
	constexpr int n_warps = d / 32;
	
	constexpr int DEN = sizeof(float) / sizeof(cuscalar_t); // scalar density, for example, float -> 1, half -> 2
	const int d_pack = d / DEN; // packed dimension

	// cuscalar_t S;
	__shared__ __align__(4) cuscalar_t S[Lt];
	__shared__ __align__(4) cuscalar_t Q[d];
	__shared__ __align__(4) cuscalar_t KV[Lt][d+DEN]; // redundant pad to avoid bank conflict on column-wise access
	__shared__ cuscalar_t rowmax; // reduce buffer
	__shared__ cuscalar_t rowsum; // reduce buffer

	// copy query to Q (last d_pack threads)
	const int query_offset = b * (nh*1*d) + h * (1*d);
	const float *query_ptr_f = reinterpret_cast<const float*>(query + query_offset);
	float *Q_ptr_f = reinterpret_cast<float*>(Q);
	if (tid >= d - d_pack && tid < d) { // last d_pack threads
		Q_ptr_f[tid - (d - d_pack)] = query_ptr_f[tid - (d - d_pack)];
	}

	// copy key to KV
	// given the matrix is squared, we can ensure coalesced memory access by vectorized load
	if (tid < d_pack) {
		for (int l=0; l<r; ++l) {
			const int key_offset = b * (nh_k*Lt*d) + hk * (Lt*d) + l * d;
			const float *key_ptr_f = reinterpret_cast<const float*>(key + key_offset);
			float *KV_ptr_f = reinterpret_cast<float*>(KV[l]);
			KV_ptr_f[tid] = key_ptr_f[tid];
		}
	}
	__syncthreads();


	// compute S = scale * Q @ KT
	// use one thread to accumulate the result for each element in S
	if (tid < r) {
		cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);
		for (int dpi = 0; dpi < d_pack; ++dpi) {
			// load 32-bit at a time
			const float q_pack = reinterpret_cast<const float*>(Q)[dpi];
			const float k_pack = reinterpret_cast<const float*>(KV[tid])[dpi];
			
			// reinterpret as cuscalar_t
			const cuscalar_t *q_cu = reinterpret_cast<const cuscalar_t*>(&q_pack);
			const cuscalar_t *k_cu = reinterpret_cast<const cuscalar_t*>(&k_pack);
			
			// unroll the process of high density scalar
			// Wish there was a super-scalar instruction set for CUDA!
			#pragma unroll
			for (int i = 0; i < DEN; ++i) {
				sim = csc::add<cuscalar_t>()(sim, csc::mul<cuscalar_t>()(q_cu[i], k_cu[i]));
			}
		}
		S[tid] = csc::mul<cuscalar_t>()(sim, scale);
	} else {
		S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
	}
	__syncthreads();

	// copy value to KV
	// given the matrix is squared, we can ensure coalesced memory access by vectorized load
	if (tid < d_pack) {
		for (int l=0; l<r; ++l) {
			const int value_offset = b * (nh_k*Lt*d) + hk * (Lt*d) + l * d;
			const float *value_ptr_f = reinterpret_cast<const float*>(value + value_offset);
			float *KV_ptr_f = reinterpret_cast<float*>(KV[l]);
			KV_ptr_f[tid] = value_ptr_f[tid];
		}
	}

	// softmax and lse of S
	{
		// reduce max of S to rowmax
		if (tid == 0) {
			rowmax = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(S, Lt);
		}
		__syncthreads();
		
		// subtract rowmax from S, exp S
		S[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S[tid], rowmax));
		__syncthreads();

		// reduce S to rowsum
		if (tid == 0) {
			rowsum = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S, Lt);
		}

		// compute lse, write to HBM
		if (tid == 0) {
			auto local_lse = csc::add<cuscalar_t>()(csc::log<cuscalar_t>()(rowsum), rowmax);
			lse[b * (nh*(Ns+1)) + h * (Ns+1) + Ns] = local_lse;
		}
		__syncthreads(); // unnecessary

		// div rowsum from S, get softmax
		S[tid] = csc::div<cuscalar_t>()(S[tid], rowsum);
		__syncthreads();
	}

	// compute output
	float *O_f = reinterpret_cast<float*>(Q); // sram reuse, just for readability
	if (tid < d_pack) {
		float o_pack;
		cuscalar_t *o_cu = reinterpret_cast<cuscalar_t*>(&o_pack);

		// init o_cu to zero
		#pragma unroll
		for (int i = 0; i < DEN; ++i) {
			o_cu[i] = cs::to_cuscalar<cuscalar_t>(0.0f);
		}

		for (int l=0; l<r; ++l) {
			// load value from KV, 32-bit at a time
			const float v_pack = reinterpret_cast<const float*>(KV[l])[tid];

			// reinterpret as cuscalar_t
			const cuscalar_t *v_cu = reinterpret_cast<const cuscalar_t*>(&v_pack);

			// unroll the process of high density scalar
			// o_cu[i] = o_cu[i] + S[l] * v_cu[i]
			const cuscalar_t s = S[l];
			#pragma unroll
			for (int i = 0; i < DEN; ++i) {
				o_cu[i] = csc::add<cuscalar_t>()(o_cu[i], csc::mul<cuscalar_t>()(s, v_cu[i]));
			}
		}
		O_f[tid] = o_pack;
	}
	__syncthreads();

	// write output to HBM
	const int out_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d) + Ns * d;
	float *out_ptr_f = reinterpret_cast<float*>(out + out_offset);
	if (tid < d_pack) {
		out_ptr_f[tid] = O_f[tid];
	}
}

template
<
	typename cuscalar_t,
	int Ns,
	int d
>
__global__ void flash_decoding_reduce_kernel
(
	const cuscalar_t * __restrict__ src, // shaped (bs, nh, Ns+1, d)
	const cuscalar_t * __restrict__ lse, // shaped (bs, nh, Ns+1)
	cuscalar_t * __restrict__ dst, // shaped (bs, nh, 1, d)
	const int bs,
	const int nh
)
{
	/**
	 * kernel launch info:
	 * grid sized (bs, nh)
	 * block sized (d, 1, 1)
	 * shared memory: 
	 * - L: max lse in a block, sizeof(cuscalar_t)
	 * - sum_buffer: sum of exps in a block, sizeof(cuscalar_t) * (Ns+1)
	 * - scaling_denom: sizeof(cuscalar_t)
	*/

	__shared__ cuscalar_t L; // max lse in a block
	__shared__ cuscalar_t sum_buffer[Ns+1]; // sum of exps in a block
	__shared__ cuscalar_t scaling_denom;

	const int b = blockIdx.x;
	const int h = blockIdx.y;
	const int tid = threadIdx.x;
	constexpr int n_warps = d / 32;
	
	const int src_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d);
	const int lse_offset = b * (nh*(Ns+1)) + h * (Ns+1);
	const int dst_offset = b * (nh*1*d) + h * (1*d) + 0 * d;

	// L = max(lse[b][h])
	if (tid == 0) {
		L = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(lse + lse_offset, Ns+1);
	}
	__syncthreads();

	for (int i=tid; i<Ns+1; i+=blockDim.x) {
		sum_buffer[i] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(lse[lse_offset + i], L));
	}
	__syncthreads();

	// scaling_denom = sum(sum_buffer)
	if (tid == 0) {
		scaling_denom = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(sum_buffer, Ns+1);
	}
	__syncthreads();

	// we assume dst is already filled with zeros
	for (int i=0; i<Ns+1; ++i) {
		dst[dst_offset + tid] = csc::add<cuscalar_t>()(dst[dst_offset + tid], csc::mul<cuscalar_t>()(src[src_offset + i*d + tid], csc::div<cuscalar_t>()(sum_buffer[i], scaling_denom)));
	}
}
