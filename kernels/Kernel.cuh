#pragma once

#include "core/Scalar.cuh"
#include "core/Vector.cuh"
#include "core/Reduction.cuh"
#include "core/DeviceOps.cuh"

namespace cs  = core::Scalar;
namespace csc = core::Scalar::CuScalar;










// 1. flash_decoding_split_kernel
//각 split (Ns) 단위로 나누어 attention score와 weighted sum 계산
//PQ code를 key_cents, value_cents로 디코딩 없이 LUT 참조로 dot-product를 수행
//partial 결과 (partial_out, partial_lse)에 저장

template
<
	typename cuscalar_t, 
	typename code_t,
	int Ns, // number of splits along the nk dimension
	int Lt, // number of key_codes and value_codes inside a tile.
	int d,
	int M,
	int C
>

__global__ void flash_decoding_split_kernel
(
	const cuscalar_t * __restrict__ ad_lut, // shaped (bs, nh, M, C)
	const code_t * __restrict__ key_codes, // shaped (bs, nh_k, nk, M)
	const code_t * __restrict__ value_codes, // shaped (bs, nh_k, nk, M)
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
	/**
	 * kernel launch info:
	 * grid sized (bs, nh, Ns)
	 * block sized (Lt, 1, 1)
	*/

	using v16_t = typename core::Vector::VectorType<16>::type; // 16 bytes

	const int b = blockIdx.x;
	const int h = blockIdx.y;
	const int sid = blockIdx.z;
	const int tid = threadIdx.x;
	const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrt(d));
	constexpr int n_warps = d / 32;

    // GQA example: nh=32, nh_k=8, query with h=(0,1,2,3),(4,5,6,7) will attend to key_codes with hk=0,1
	const int hk = h / (nh / nh_k);

    __shared__ cuscalar_t S[Lt]; // regarded as [1, Lt]
	__shared__ cuscalar_t prev_rowmax;
	__shared__ cuscalar_t rowmax;
	__shared__ cuscalar_t prev_sum_exp;
	__shared__ cuscalar_t sum_exp; // denoted as l in the paper https://crfm.stanford.edu/2023/07/17/flash2.html
	__shared__ cuscalar_t online_scale;

	__shared__ cuscalar_t output[d]; // regarded as [1, d] or [1, M, d_m]
	__shared__ __align__(16) code_t local_codes[Lt*M]; 

	// if (tid == blockDim.x - 1) {
	if (tid == 0) {
		prev_rowmax  = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		prev_sum_exp = cs::to_cuscalar<cuscalar_t>(0.0f);
		rowmax       = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		sum_exp      = cs::to_cuscalar<cuscalar_t>(0.0f);
	}

    core::DeviceOps::block_fill_zero<cuscalar_t>(output, d, blockDim.x, tid);
    __syncthreads();

    const int lut_offset = b * (nh*M*C) + h * (M*C);
	// in a split, loop over all tiles
	const int split_j_start = sid * Ls;
	const int split_j_end = min((sid + 1) * Ls, nk);
	code_t key_code = 0;
	int local_lut_offset = 0;
    v16_t key_code_batch;

    for (int tile_j_start=split_j_start; tile_j_start<split_j_end; tile_j_start+=Lt) {
		const int tile_j_end = min(tile_j_start + Lt, split_j_end);
		const int tile_j_len = tile_j_end - tile_j_start; // <= Lt

		core::DeviceOps::block_copy<code_t>(local_codes, key_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M, tile_j_len * M, blockDim.x, tid);
		__syncthreads();
		// S = scale * q @ KT
		if (tid < tile_j_len) { 
			local_lut_offset = 0;
			cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);	

			for (int m = 0; m < M / sizeof(v16_t); ++m) {
				key_code_batch = reinterpret_cast<v16_t&>(local_codes[tid * M + m * sizeof(v16_t)]);
				local_lut_offset = C * m * sizeof(v16_t);

				code_t *key_code_batch_ptr = reinterpret_cast<code_t*>(&key_code_batch);
				for (int i = 0; i < sizeof(v16_t); ++i) {
					key_code = key_code_batch_ptr[i];
					sim = csc::add<cuscalar_t>()(sim, ad_lut[lut_offset + local_lut_offset + i * C + key_code]);
				}
			}
			S[tid] = csc::mul<cuscalar_t>()(sim, scale);
		} else {
            S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
        }
		__syncthreads();

		if (tid == 0) {
			// reduce S to rowmax
			rowmax = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(S, Lt);
			rowmax = csc::max<cuscalar_t>()(rowmax, prev_rowmax);
			online_scale = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(prev_rowmax, rowmax));
			prev_rowmax = rowmax;
		}

		__syncthreads();
		
		// subs S with rowmax, exp S
		S[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S[tid], rowmax));


		// output = output * online_scale + S @ V, we decode V on-the-fly
        core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::mul>(output, output, online_scale, d, blockDim.x, tid);
		core::DeviceOps::block_copy<code_t>(local_codes, value_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M, tile_j_len * M, blockDim.x, tid);
		__syncthreads();

		// We have threads tid = 0, 1, 2, ..., Lt-1 and add S (tile_j_len) @ V (tile_j_len, M, d/M) to output (M, d/M)
		// If we parallelize over tile_j_len (which is a natural choice by blockDim.x), we have to use atomicAdd, which
		// will lead to write contention even if we use circular shift over M, as typically tile_j_len > M.
		// And, atomic operation itself is not efficient even without contention. Lock aquirement and release can be costly.
		// So, we parallelize over d and use one single thread to sum up the output on each dimension.
		// This implementation makes Lt=d the most performant choice.

		for (int i=tid; i<d; i+=blockDim.x) {
			const int m = i / (d/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to m = 0, 0, 1, 1, ..., M-1, M-1
			const int k = i % (d/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to k = 0, 1, 0, 1, ..., 0, 1
			cuscalar_t sum = cs::to_cuscalar<cuscalar_t>(0.0f);
			for (int j=tile_j_start; j<tile_j_end; ++j) {
				const int value_code = static_cast<int>(local_codes[(j-tile_j_start)*M + m]);
				sum = csc::add<cuscalar_t>()(sum, csc::mul<cuscalar_t>()(S[j-tile_j_start], value_cents[m * C * (d/M) + value_code * (d/M) + k]));
			}
			output[i] = csc::add<cuscalar_t>()(output[i], sum);
		}
		__syncthreads();

		// reduce S to sum_exp
		if (tid == 0) {
			sum_exp = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S, Lt);
		}
		__syncthreads();

        sum_exp = csc::add<cuscalar_t>()(csc::mul<cuscalar_t>()(online_scale, prev_sum_exp), sum_exp);
        prev_sum_exp = sum_exp;

		if (isnan(online_scale) || isnan(sum_exp)) {
				printf("[NaN DETECT] online_scale=%f prev_rowmax=%f rowmax=%f\n",
					(float)online_scale, (float)prev_rowmax, (float)rowmax);
			}
	}

	const int out_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d) + sid * d;
	core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::div>(out + out_offset, output, sum_exp, d, blockDim.x, tid);
    if (tid == 0) {
		lse[b * (nh*(Ns+1)) + h * (Ns+1) + sid] = csc::add<cuscalar_t>()(csc::log<cuscalar_t>()(sum_exp), rowmax);
	}
}












// 2. flash_decoding_residual_kernel
//key_residuals, value_residuals는 PQ로 표현되지 않은 고정 길이 토큰 (예: anchor token or recent r tokens)
//이 구간에서는 FP16 원본 벡터로 attention을 직접 계산
//partial buffer의 마지막 슬롯(Ns+1 위치)에 저장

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
















// 3. flash_decoding_reduce_kernel
// Ns개의 partial attention 결과와 residual 결과를 softmax weight 기반으로 합산
// 최종 attention output [bs, nh, 1, d] 완성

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


template<
	typename cuscalar_t,
	typename code_t,
	int Ns,
	int Lt,
	int D,
	int M,
	int C6, int C8, int C10
>
__global__ void flash_decoding_split_kernel_multi(
    const __half* __restrict__ ad_lut6,
    const __half* __restrict__ ad_lut8,
    const __half* __restrict__ ad_lut10,
    const uint16_t* __restrict__ key_codes,
    const uint8_t* __restrict__ key_codes_mid,
    const uint8_t* __restrict__ value_codes,
    const __half* __restrict__ value_cents,
    cuscalar_t* __restrict__ out,
    cuscalar_t* __restrict__ lse,
    int bs, int nh, int nh_k, int nk, int Ls,
    bool lut_transposed
)
{
	using v16_t = typename core::Vector::VectorType<16>::type;

	const int b   = blockIdx.x;
	const int h   = blockIdx.y;
	const int sid = blockIdx.z;
	const int tid = threadIdx.x;
	// const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrtf((float)D));
	const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrtf((float)(D / M)));

	const int hk  = h / (nh / nh_k);
    constexpr int n_warps = D / 32;

    __shared__ cuscalar_t S[Lt]; // regarded as [1, Lt]
	__shared__ cuscalar_t prev_rowmax;
	__shared__ cuscalar_t rowmax;
	__shared__ cuscalar_t prev_sum_exp;
	__shared__ cuscalar_t sum_exp; // denoted as l in the paper https://crfm.stanford.edu/2023/07/17/flash2.html
	__shared__ cuscalar_t online_scale;
    
	__shared__ cuscalar_t output[D]; // regarded as [1, d] or [1, M, d_m]

    __shared__ __align__(16) uint16_t local_codes_u16[Lt * M];
    __shared__ __align__(16) uint8_t  local_codes_u8[Lt * M];
    __syncthreads();

	const __half* lut_ptr6  = reinterpret_cast<const __half*>(ad_lut6);
	const __half* lut_ptr8  = reinterpret_cast<const __half*>(ad_lut8);
	const __half* lut_ptr10 = reinterpret_cast<const __half*>(ad_lut10);

	if (tid == blockDim.x - 1) {
		prev_rowmax  = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		prev_sum_exp = cs::to_cuscalar<cuscalar_t>(0.0f);
		rowmax       = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		sum_exp      = cs::to_cuscalar<cuscalar_t>(0.0f);
	}

	core::DeviceOps::block_fill_zero<cuscalar_t>(output, D, blockDim.x, tid);
	__syncthreads();

	const int split_j_start = sid * Ls;
	const int split_j_end   = min((sid + 1) * Ls, nk);
	code_t key_code = 0;
	int local_lut_offset = 0;

	// // 이전 방식으로 해보자
	// const int lut_offset6  = ((b * nh + h) * M + m) * C6;
	// const int lut_offset8  = ((b * nh + h) * M + m) * C8;
	// const int lut_offset10 = ((b * nh + h) * M + m) * C10;	
	// // 끝

	if (b==0 && h==0 && sid==0 && tid==0) {
		printf("[CHECK] ad_lut6 stride? b=%d h=%d lut_offset6(base)=%d\n",
				 b, h, ((b * nh + h) * M + 0) * C6);
	}


	for (int tile_j_start = split_j_start; tile_j_start < split_j_end; tile_j_start += Lt) {
		prev_rowmax  = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		prev_sum_exp = cs::to_cuscalar<cuscalar_t>(0.0f);

		__syncthreads();

		const int tile_j_end = min(tile_j_start + Lt, split_j_end);
		const int tile_j_len = tile_j_end - tile_j_start;

		// ⚠️ tile_j_len이 0 이하이면 무시
		if (tile_j_len <= 0) {
			if (b == 0 && h == 0 && sid == 0 && tid == 0)
				printf("[WARN] skip tile_j_start=%d (len=%d)\n", tile_j_start, tile_j_len);
			continue;
		}
		
		//초기화 빠짐.

		// // 초기화 넣어봄. 
		for (int idx = tid; idx < Lt * M; idx += blockDim.x) {
			local_codes_u16[idx] = 0;
			local_codes_u8[idx]  = 0;
		}
		__syncthreads();

		// for (int idx = tid; idx < tile_j_len * M; idx += blockDim.x)
		// 	local_codes_u16[idx] = key_codes[b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M + idx];
		// __syncthreads();

		// for (int idx = tid; idx < tile_j_len * M; idx += blockDim.x)
		// 	local_codes_u8[idx] = key_codes_mid[b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M + idx];
		// __syncthreads();

      // high + low tier (6bit, 10bit)
        core::DeviceOps::block_copy<uint16_t>(
			local_codes_u16,
			key_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M,
			tile_j_len * M,
			blockDim.x, tid);

		// mid tier (8bit)
		core::DeviceOps::block_copy<uint8_t>(
				local_codes_u8,
				key_codes_mid + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M,
				tile_j_len * M,
				blockDim.x, tid);
		__syncthreads();


        if (tid < tile_j_len) { 
            // local_lut_offset = 0;
            cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);

				float sim_f = 0.0f;

            for (int m = 0; m < M; ++m) {

                // const int base_m = m * (sizeof(v16_t) / sizeof(uint16_t));  // = m * 8
                const core::Scalar::CuScalar::f16* lut_ptr;
                //int Cx;
                int code = 0;
					 // int lut_offset_tier = 0;
					 float val = 0.0f;

					//  printf("[DEBUG] b=%d h=%d m=%d\n", b, h, m);
					//  printf("[DEBUG] nh=%d M=%d\n", nh, M);
					//  printf("[DEBUG] C6=%d C8=%d C10=%d\n", C6, C8, C10);
					 const int lut_offset6  = ((b * nh + h) * M + m) * C6;
					 const int lut_offset8  = ((b * nh + h) * M + m) * C8;
					 const int lut_offset10 = ((b * nh + h) * M + m) * C10;	

					 uint16_t packed = local_codes_u16[tid * M + m];

                if ((m >= 12 && m <= 15) || (m >= 28 && m <= 31)) {
							// // lut_ptr = ad_lut10;
							// lut_ptr = lut_ptr10;
							// // lut_offset_tier = lut_offset10;
							// Cx = C10;
							// //if (tid * M + m >= Lt * M) continue;

							//Cx = C10;
							code = (packed >> 6) & 0x3FF;
							//val = __half2float(lut_ptr10[lut_offset10 + code]);
							sim_f += __half2float(lut_ptr10[lut_offset10 + code]);
                } 

                else if ((m >= 4 && m <= 11) || (m >= 20 && m <= 27)) {
                    	// // lut_ptr = ad_lut8;
							// lut_ptr = lut_ptr8;
							// // lut_offset_tier = lut_offset8;
							// Cx = C8;
							// //if (tid * M + m >= Lt * M) continue;
							//Cx = C8;
							code = static_cast<int>(local_codes_u8[tid * M + m]);
							// val = __half2float(lut_ptr8[lut_offset8 + code]);
							sim_f += __half2float(lut_ptr8[lut_offset8 + code]);
                } 
                else {
							// lut_ptr = lut_ptr6;
							// //lut_offset_tier = lut_offset6;
                    	// Cx = C6;
							// //if (tid * M + m >= Lt * M) continue;
						
							//Cx = C6;
							code = packed & 0x3F;
							// val = __half2float(lut_ptr6[lut_offset6 + code]);
							sim_f += __half2float(lut_ptr6[lut_offset6 + code]);
							// printf("[DEBUG] lut_offset6=%d code=%d val=%f\n", lut_offset6, code, val);
							// printf("[DEBUG] lut_ptr6[lut_offset6 + code]=%f\n", __half2float(lut_ptr6[lut_offset6 + code]));
                }

					// // [1,32,32,1,Cx]
					// printf("nh, M", nh, M);
					// printf("[DEBUG] b=%d h=%d m=%d Cx=%d code=%d\n", b, h, m, Cx, code);
					// const int offset = ((b * nh + h) * M + m) * Cx + code;

					// float val = __half2float(lut_ptr[offset]);
					// sim = csc::add<cuscalar_t>()(sim, cs::to_cuscalar<cuscalar_t>(val));

					// if (b==0 && h==0 && sid==0 && tid==0)
					// 	printf("[DEBUG] m=%d code=%d val=%f offset=%d lut_ptr[offset]=%f\n",
					// 			m, code, val, offset, __half2float(lut_ptr[offset]));
				/*
				[CHECK] nk=8191 Ns=32 Ls=256 Lt=128
				[DEBUG] m=0 code=26 val=-0.012016 offset=26 lut_ptr[offset]=-0.012016
				[DEBUG] m=1 code=49 val=0.335693 offset=113 lut_ptr[offset]=0.335693
				*/

            }
			// S[tid] = cs::to_cuscalar<cuscalar_t>(__half2float(sim) * __half2float(scale));

			S[tid] = __float2half(sim_f * (1.0f / sqrtf((float)(D))));

			// S[tid] = csc::mul<cuscalar_t>()(sim, scale);
			// printf("[tid < tile_j_len] S[tid]=%f\n", S[tid]);
        } 		
		else {
            S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
			// printf("no tid version");
        }
		__syncthreads();





		if (tid == 0) {
			// reduce S to rowmax
			rowmax = core::DeviceOps::single_thread_reduce<core::Scalar::CuScalar::f16, core::Reduction::MaxReduction>(S, Lt);

			rowmax = csc::max<cuscalar_t>()(rowmax, prev_rowmax);
			online_scale = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(prev_rowmax, rowmax));
			prev_rowmax = rowmax;

			// printf("[DEBUG] rowmax=%f sum_exp=%f\n", __half2float(rowmax), __half2float(sum_exp));
		}
		__syncthreads();
		
		// subs S with rowmax, exp S
		S[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S[tid], rowmax));
		// output = output * online_scale + S @ V, we decode V on-the-fly
      core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::mul>(output, output, online_scale, D, blockDim.x, tid);
		//core::DeviceOps::block_copy<code_t>(local_codes, value_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M, tile_j_len * M, blockDim.x, tid);
		core::DeviceOps::block_copy<uint8_t>(
            local_codes_u8,
            value_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M,
            tile_j_len * M,
            blockDim.x, tid);
        __syncthreads();

		for (int i=tid; i<D; i+=blockDim.x) {
			const int m = i / (D/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to m = 0, 0, 1, 1, ..., M-1, M-1
			const int k = i % (D/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to k = 0, 1, 0, 1, ..., 0, 1
			cuscalar_t sum = cs::to_cuscalar<cuscalar_t>(0.0f);
			for (int j=tile_j_start; j<tile_j_end; ++j) {
				const int value_code = static_cast<int>(local_codes_u8[(j-tile_j_start)*M + m]);
				sum = csc::add<cuscalar_t>()(sum, csc::mul<cuscalar_t>()(S[j-tile_j_start], value_cents[m * C8 * (D/M) + value_code * (D/M) + k]));
			}
			output[i] = csc::add<cuscalar_t>()(output[i], sum);
		}
		__syncthreads();

		// reduce S to sum_exp
		if (tid == 0) {
			sum_exp = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S, Lt);
		}
		__syncthreads();

        sum_exp = csc::add<cuscalar_t>()(csc::mul<cuscalar_t>()(online_scale, prev_sum_exp), sum_exp);
        prev_sum_exp = sum_exp;
	}

	const int out_offset = b * (nh*(Ns+1)*D) + h * ((Ns+1)*D) + sid * D;
	core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::div>(out + out_offset, output, sum_exp, D, blockDim.x, tid);
    if (tid == 0) {
		lse[b * (nh*(Ns+1)) + h * (Ns+1) + sid] = csc::add<cuscalar_t>()(csc::log<cuscalar_t>()(sum_exp), rowmax);
	}
}




// template<
// 	typename cuscalar_t,
// 	typename code_t,
// 	int Ns,
// 	int Lt,
// 	int D,
// 	int M,
// 	int C6, int C8, int C10
// >
// __global__ void flash_decoding_split_kernel_multi(
//     const __half* __restrict__ ad_lut6,
//     const __half* __restrict__ ad_lut8,
//     const __half* __restrict__ ad_lut10,
//     const uint16_t* __restrict__ key_codes,
//     const uint8_t* __restrict__ key_codes_mid,
//     const uint8_t* __restrict__ value_codes,
//     const __half* __restrict__ value_cents,
//     cuscalar_t* __restrict__ out,
//     cuscalar_t* __restrict__ lse,
//     int bs, int nh, int nh_k, int nk, int Ls,
//     bool lut_transposed
// )
// {
// 	using v16_t = typename core::Vector::VectorType<16>::type;

// 	const int b   = blockIdx.x;
// 	const int h   = blockIdx.y;
// 	const int sid = blockIdx.z;
// 	const int tid = threadIdx.x;
// 	const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrtf((float)D));
// 	const int hk  = h / (nh / nh_k);
//     constexpr int n_warps = D / 32;

//     __shared__ cuscalar_t S[Lt]; // regarded as [1, Lt]
// 	__shared__ cuscalar_t prev_rowmax;
// 	__shared__ cuscalar_t rowmax;
// 	__shared__ cuscalar_t prev_sum_exp;
// 	__shared__ cuscalar_t sum_exp; // denoted as l in the paper https://crfm.stanford.edu/2023/07/17/flash2.html
// 	__shared__ cuscalar_t online_scale;
    
// 	__shared__ cuscalar_t output[D]; // regarded as [1, d] or [1, M, d_m]

//     __shared__ __align__(16) uint16_t local_codes_u16[Lt * M];
//     __shared__ __align__(16) uint8_t  local_codes_u8[Lt * M];
//     __syncthreads();

// 	const __half* lut_ptr6  = reinterpret_cast<const __half*>(ad_lut6);
// 	const __half* lut_ptr8  = reinterpret_cast<const __half*>(ad_lut8);
// 	const __half* lut_ptr10 = reinterpret_cast<const __half*>(ad_lut10);

// 	if (tid == blockDim.x - 1) {
// 		prev_rowmax  = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
// 		prev_sum_exp = cs::to_cuscalar<cuscalar_t>(0.0f);
// 		rowmax       = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
// 		sum_exp      = cs::to_cuscalar<cuscalar_t>(0.0f);
// 	}

// 	core::DeviceOps::block_fill_zero<cuscalar_t>(output, D, blockDim.x, tid);
// 	__syncthreads();

// 	const int split_j_start = sid * Ls;
// 	const int split_j_end   = min((sid + 1) * Ls, nk);
// 	code_t key_code = 0;
// 	int local_lut_offset = 0;

// 	for (int tile_j_start = split_j_start; tile_j_start < split_j_end; tile_j_start += Lt) {

// 		const int tile_j_end = min(tile_j_start + Lt, split_j_end);
// 		const int tile_j_len = tile_j_end - tile_j_start;

// 		// ⚠️ tile_j_len이 0 이하이면 무시
// 		if (tile_j_len <= 0) {
// 			if (b == 0 && h == 0 && sid == 0 && tid == 0)
// 				printf("[WARN] skip tile_j_start=%d (len=%d)\n", tile_j_start, tile_j_len);
// 			continue;
// 		}


// 		// 초기화
// 		for (int idx = tid; idx < Lt * M; idx += blockDim.x)
// 			local_codes_u16[idx] = 0;
// 		for (int idx = tid; idx < Lt * M; idx += blockDim.x)
// 			local_codes_u8[idx] = 0;
// 		__syncthreads();


//         for (int idx = tid; idx < tile_j_len * M; idx += blockDim.x)
//             local_codes_u16[idx] = key_codes[b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M + idx];
//         __syncthreads();

//         for (int idx = tid; idx < tile_j_len * M; idx += blockDim.x)
//             local_codes_u8[idx] = key_codes_mid[b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M + idx];
//         __syncthreads();



// 		// if (tid == 0)
//     	// 	printf("[DEBUG] tile_j_len=%d blockDim.x=%d\n", tile_j_len, blockDim.x);


//         if (tid < tile_j_len) { 
//             local_lut_offset = 0;
//             cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);

//             for (int m = 0; m < M; ++m) {

//                 // const int base_m = m * (sizeof(v16_t) / sizeof(uint16_t));  // = m * 8
//                 const core::Scalar::CuScalar::f16* lut_ptr;
//                 int Cx;
//                 int code = 0;

//                 if ((m >= 12 && m <= 15) || (m >= 28 && m <= 31)) {
//                     // lut_ptr = ad_lut10;
// 					lut_ptr = lut_ptr10;
// 					//lut_offset_tier = lut_offset10;
//                     Cx = C10;

// 					// if (tid * M + m >= Lt * M) continue;
//                     uint16_t packed = local_codes_u16[tid * M + m];
//                     code = (packed >> 6) & 0x3FF;
//                 } 

//                 else if ((m >= 4 && m <= 11) || (m >= 20 && m <= 27)) {
//                     // lut_ptr = ad_lut8;
// 					lut_ptr = lut_ptr8;
//                     Cx = C8;
// 					// if (tid * M + m >= Lt * M) continue;

//                     code = static_cast<int>(local_codes_u8[tid * M + m]);
//                 } 
//                 else {
// 					lut_ptr = lut_ptr6;
//                     Cx = C6;
// 					// if (tid * M + m >= Lt * M) continue;
//                     uint16_t packed = local_codes_u16[tid * M + m];
//                     code = packed & 0x3F;
//                 }
// 				// [1,32,32,1,Cx]
// 				const int offset = ((b * nh + h) * M + m) * Cx + code;

// 				float val = __half2float(lut_ptr[offset]);
// 				sim = csc::add<cuscalar_t>()(sim, cs::to_cuscalar<cuscalar_t>(val));

// 				if (b==0 && h==0 && sid==0 && tid==0)
// 					printf("[DEBUG] m=%d code=%d val=%f offset=%d lut_ptr[offset]=%f\n",
//         					m, code, val, offset, __half2float(lut_ptr[offset]));
// 				/*
// 				[CHECK] nk=8191 Ns=32 Ls=256 Lt=128
// 				[DEBUG] m=0 code=26 val=-0.012016 offset=26 lut_ptr[offset]=-0.012016
// 				[DEBUG] m=1 code=49 val=0.335693 offset=113 lut_ptr[offset]=0.335693
// 				*/

//             }
// 			S[tid] = cs::to_cuscalar<cuscalar_t>(__half2float(sim) * __half2float(scale));
// 			printf("[tid < tile_j_len] S[tid]=%f, sim=%f, scale=%f\n", S[tid], __half2float(sim), __half2float(scale));
//         } 		
// 		else {
//             S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
// 			printf("[no tid version] S[tid]=%f\n", S[tid]);
//         }
// 		__syncthreads();

// 		if (tid == 0) {
// 			// reduce S to rowmax
// 			rowmax = core::DeviceOps::single_thread_reduce<core::Scalar::CuScalar::f16, core::Reduction::MaxReduction>(S, Lt);

// 			rowmax = csc::max<cuscalar_t>()(rowmax, prev_rowmax);
// 			online_scale = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(prev_rowmax, rowmax));
// 			prev_rowmax = rowmax;

// 			printf("[DEBUG] rowmax=%f sum_exp=%f\n", __half2float(rowmax), __half2float(sum_exp));
// 		}
// 		__syncthreads();
		
// 		// subs S with rowmax, exp S
// 		S[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S[tid], rowmax));
// 		// output = output * online_scale + S @ V, we decode V on-the-fly
//         core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::mul>(output, output, online_scale, D, blockDim.x, tid);
// 		//core::DeviceOps::block_copy<code_t>(local_codes, value_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M, tile_j_len * M, blockDim.x, tid);
// 		core::DeviceOps::block_copy<uint8_t>(
//             local_codes_u8,
//             value_codes + b * (nh_k*nk*M) + hk * (nk*M) + tile_j_start * M,
//             tile_j_len * M,
//             blockDim.x, tid);
//         __syncthreads();

// 		for (int i=tid; i<D; i+=blockDim.x) {
// 			const int m = i / (D/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to m = 0, 0, 1, 1, ..., M-1, M-1
// 			const int k = i % (D/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to k = 0, 1, 0, 1, ..., 0, 1
// 			cuscalar_t sum = cs::to_cuscalar<cuscalar_t>(0.0f);
// 			for (int j=tile_j_start; j<tile_j_end; ++j) {
// 				const int value_code = static_cast<int>(local_codes_u8[(j-tile_j_start)*M + m]);
// 				sum = csc::add<cuscalar_t>()(sum, csc::mul<cuscalar_t>()(S[j-tile_j_start], value_cents[m * C8 * (D/M) + value_code * (D/M) + k]));
// 			}
// 			output[i] = csc::add<cuscalar_t>()(output[i], sum);
// 		}
// 		__syncthreads();

// 		// reduce S to sum_exp
// 		if (tid == 0) {
// 			sum_exp = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S, Lt);
// 		}
// 		__syncthreads();

//         sum_exp = csc::add<cuscalar_t>()(csc::mul<cuscalar_t>()(online_scale, prev_sum_exp), sum_exp);
//         prev_sum_exp = sum_exp;
// 	}

// 	const int out_offset = b * (nh*(Ns+1)*D) + h * ((Ns+1)*D) + sid * D;
// 	core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::div>(out + out_offset, output, sum_exp, D, blockDim.x, tid);
//     if (tid == 0) {
// 		lse[b * (nh*(Ns+1)) + h * (Ns+1) + sid] = csc::add<cuscalar_t>()(csc::log<cuscalar_t>()(sum_exp), rowmax);
// 	}
// }
