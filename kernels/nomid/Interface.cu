#include "Kernel.cuh"

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess) 
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

using u8 = uint8_t;
using f16 = core::Scalar::AtScalar::f16;

template
<
	typename scalar_t,
	typename code_t,
	const int Ns,
	const int Lt,
	const int d,
	const int M,
	const int C6,
	const int C10
>
torch::Tensor flash_decoding_allocated_buffer
(
	const torch::Tensor query, // shaped (bs, nh, 1, d)
	const torch::Tensor key_codes, // shaped (bs, nh_k, nk, M), [1, 8, 8188, 16]
	const torch::Tensor value_codes, // shaped (bs, nh_k, nk, M)
	// const torch::Tensor key_cents, // shaped (M, C, d/M)
	const torch::Tensor key_cents_low,   // (6bit용)
    const torch::Tensor key_cents_high,  // (10bit용)

	const torch::Tensor value_cents, // shaped (M, C, d/M)
	const torch::Tensor key_residuals, // shaped (bs, nh_k, Lt, d)
	const torch::Tensor value_residuals, // shaped (bs, nh_k, Lt, d)
	const int r, // residual length, 0 < r <= Lt
	const torch::Tensor partial_out_buffer, // shaped (bs, nh, Ns+1, d)
	const torch::Tensor partial_lse_buffer // shaped (bs, nh, Ns+1)
)
{
	const int bs = query.size(0);
	const int nh = query.size(1);
	const int nh_k = key_codes.size(1);  // key value head 개수, 8
	const int nk = key_codes.size(2); // prefill token 개수, 8188
	const int Ls = (nk + Ns - 1) / Ns; // number of key_codes and value_codes inside a split.

	// original code
	// auto query_reshaped = query.reshape({bs, nh, 1, M, d/M}).transpose(2, 3);
	// auto ad_lut = at::matmul(query_reshaped, key_cents.transpose(1, 2));
	// query_reshaped = torch::Tensor(); // release memory

    // -------------------------------
    // ② m index 재배열 (low → high → low → high)
    // -------------------------------
    std::vector<int64_t> low_idx, high_idx;
    for (int i = 0; i < M; i++) {
        if ((i >= 0 && i < 8) || (i >= 16 && i < 24))
            low_idx.push_back(i);
        else
            high_idx.push_back(i);
    }
    auto options = torch::TensorOptions().dtype(torch::kLong).device(query.device());
    auto idx_low  = torch::tensor(low_idx, options);
    auto idx_high = torch::tensor(high_idx, options);

    // -------------------------------
    // ③ key centroid도 절반으로 slicing
    // -------------------------------
    auto key_cents_low_cut  = key_cents_low.index_select(0, idx_low);   
    auto key_cents_high_cut = key_cents_high.index_select(0, idx_high); 

    // -------------------------------
    // ④ query도 동일하게 절반 나눔
    // -------------------------------
    auto q_reshape = query.reshape({bs, nh, 1, M, d / M}).transpose(2, 3);
    auto q_low  = q_reshape.index_select(2, idx_low);
    auto q_high = q_reshape.index_select(2, idx_high);

	// std::cout << q_reshape.sizes() << std::endl;
	// std::cout << "q_low shape : " << q_low.sizes()  << std::endl;
	// std::cout << "q_high shape: " << q_high.sizes() << std::endl;

    // -------------------------------
    // ⑤ LUT 계산
    // -------------------------------
    auto ad_lut_low  = at::matmul(q_low,  key_cents_low_cut.transpose(1, 2)).contiguous();
    auto ad_lut_high = at::matmul(q_high, key_cents_high_cut.transpose(1, 2)).contiguous();
	
	// std::cout << "ad_lut_low shape: " << ad_lut_low.sizes() << std::endl;
	// std::cout << "ad_lut_high shape: " << ad_lut_high.sizes() << std::endl;

	// 4번 위해 잠깐 추가. 
	// auto ad_lut = torch::cat({ad_lut_low, ad_lut_high}, 2);

    // 메모리 해제
    q_low = torch::Tensor();
    q_high = torch::Tensor();
    key_cents_low_cut = torch::Tensor();
    key_cents_high_cut = torch::Tensor();
    q_reshape = torch::Tensor();

	using cuscalar_t = typename cs::at2cu<scalar_t>::type;
	cuscalar_t *partial_out = reinterpret_cast<cuscalar_t*>(partial_out_buffer.data_ptr<scalar_t>());
	cuscalar_t *partial_lse = reinterpret_cast<cuscalar_t*>(partial_lse_buffer.data_ptr<scalar_t>());
	// printf("[KARGS] bs=%d nh=%d nh_k=%d nk=%d M=%d Ns=%d Lt=%d Ls=%d C6=%d C10=%d\n",
	// 	bs, nh, nh_k, nk, M, Ns, Lt, Ls, C6, C10);
	// printf("[SHAPES] key_codes=(%ld,%ld,%ld,%ld) value_codes=(%ld,%ld,%ld,%ld)\n",
	// 	key_codes.size(0),key_codes.size(1),key_codes.size(2),key_codes.size(3),
	// 	value_codes.size(0),value_codes.size(1),value_codes.size(2),value_codes.size(3));
	// printf("[CENTS] k_low=(%ld,%ld,%ld) k_high=(%ld,%ld,%ld) v=(%ld,%ld,%ld)\n",
	// 	key_cents_low.size(0),key_cents_low.size(1),key_cents_low.size(2),
	// 	key_cents_high.size(0),key_cents_high.size(1),key_cents_high.size(2),
	// 	value_cents.size(0),value_cents.size(1),value_cents.size(2));
	
	{
		dim3 split_grid(bs, nh, Ns); // original code
		//dim3 split_grid(bs, nh, Ls); // 잠시 수정!
		dim3 split_block(Lt, 1, 1);
		
		flash_decoding_split_kernel<cuscalar_t, uint8_t, Ns, Lt, d, M, C6, C10><<<split_grid, split_block>>>(
			reinterpret_cast<const cuscalar_t*>(ad_lut_low.data_ptr<scalar_t>()),
			reinterpret_cast<const cuscalar_t*>(ad_lut_high.data_ptr<scalar_t>()),
		    key_codes.data_ptr<uint16_t>(),
            value_codes.data_ptr<uint8_t>(),
			reinterpret_cast<const cuscalar_t*>(value_cents.data_ptr<scalar_t>()),
			partial_out,
			partial_lse,
			bs,
			nh,
			nh_k,
			nk,
			Ls
		);
		
		gpuErrchk(cudaPeekAtLastError());
	}
	ad_lut_low = torch::Tensor();
	ad_lut_high = torch::Tensor();

	// Fill partial_out[:, :, -1] and partial_lse[:, :, -1]
	{
		dim3 residual_grid(bs, nh);
		dim3 residual_block(d, 1, 1);
		// constexpr int DEN = sizeof(float) / sizeof(cuscalar_t); // scalar density, for example, float -> 1, half -> 2
		flash_decoding_residual_kernel<cuscalar_t, Ns, Lt, d><<<residual_grid, residual_block>>>(
			reinterpret_cast<const cuscalar_t*>(query.data_ptr<scalar_t>()),
			reinterpret_cast<const cuscalar_t*>(key_residuals.data_ptr<scalar_t>()),
			reinterpret_cast<const cuscalar_t*>(value_residuals.data_ptr<scalar_t>()),
			r,
			partial_out,
			partial_lse,
			bs,
			nh,
			nh_k
		);

		gpuErrchk(cudaPeekAtLastError());
	}
		
	// Reduce partial_out and partial_lse to out
	torch::Tensor out = torch::zeros({bs, nh, 1, d}, query.options());
	{
		dim3 reduce_grid(bs, nh);
		dim3 reduce_block(d, 1, 1);
		
		flash_decoding_reduce_kernel<cuscalar_t, Ns, d><<<reduce_grid, reduce_block>>>(
			partial_out,
			partial_lse,
			reinterpret_cast<cuscalar_t*>(out.data_ptr<scalar_t>()),
			bs,
			nh
		);
		
		gpuErrchk(cudaPeekAtLastError());
	}
	return out;
}

#define register_flash_decoding_allocated_buffer(T, code_alias, Nsv, Ltv, dv, Mv, C6v, C10v) \
	torch::Tensor flash_decoding_allocated_buffer_##T##code_alias##_Ns##Nsv##Lt##Ltv##d##dv##M##Mv##C##C6v##C##C10v( \
		const torch::Tensor query, \
		const torch::Tensor key_codes, \
		const torch::Tensor value_codes, \
		const torch::Tensor key_cents_low, \
		const torch::Tensor key_cents_high, \
		const torch::Tensor value_cents, \
		const torch::Tensor key_residuals, \
		const torch::Tensor value_residuals, \
		const int r, \
		const torch::Tensor partial_out_buffer, \
		const torch::Tensor partial_lse_buffer \
	) { \
		return flash_decoding_allocated_buffer<T, code_alias, Nsv, Ltv, dv, Mv, C6v, C10v>( \
			query, \
			key_codes, \
			value_codes, \
			key_cents_low, \
			key_cents_high, \
			value_cents, \
			key_residuals, \
			value_residuals, \
			r, \
			partial_out_buffer, \
			partial_lse_buffer \
		); \
}
register_flash_decoding_allocated_buffer(f16, u8, 2, 64, 64, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 2, 64, 64, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 2, 64, 64, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 2, 128, 128, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 2, 128, 128, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 2, 128, 128, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 4, 64, 64, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 4, 64, 64, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 4, 64, 64, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 4, 128, 128, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 4, 128, 128, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 4, 128, 128, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 8, 64, 64, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 8, 64, 64, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 8, 64, 64, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 8, 128, 128, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 8, 128, 128, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 8, 128, 128, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 16, 64, 64, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 16, 64, 64, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 16, 64, 64, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 16, 128, 128, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 16, 128, 128, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 16, 128, 128, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 32, 64, 64, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 32, 64, 64, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 32, 64, 64, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 32, 128, 128, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 32, 128, 128, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 32, 128, 128, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 64, 64, 64, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 64, 64, 64, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 64, 64, 64, 64, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 64, 128, 128, 16, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 64, 128, 128, 32, 64, 1024);
register_flash_decoding_allocated_buffer(f16, u8, 64, 128, 128, 64, 64, 1024);
