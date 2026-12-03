#include "Kernel.cuh"

// #define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
// inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
// {
//    if (code != cudaSuccess) 
//    {
//       fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
//       if (abort) exit(code);
//    }
// }

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__, __func__); }

inline void gpuAssert(cudaError_t code, const char *file, int line,
                      const char *func, bool abort=true)
{
    if (code != cudaSuccess) 
    {
        const char* err_str = cudaGetErrorString(code);
        const char* err_name = cudaGetErrorName(code);
        fprintf(stderr,
            "\n===============================================\n"
            "🚨 GPU Runtime Error Detected!\n"
            "Error Name : %s\n"
            "Error Desc : %s\n"
            "File       : %s\n"
            "Function   : %s\n"
            "Line       : %d\n"
            "===============================================\n\n",
            err_name, err_str, file, func, line);

        if (abort) {
            cudaDeviceReset();  // GPU 상태 초기화 (optional)
            exit(code);
        }
    }
}


using u8 = uint8_t;
using u16 = uint16_t;
using f16 = core::Scalar::AtScalar::f16;

template<
    typename scalar_t,
    typename code_t,
    const int Ns,
    const int Lt,
    const int D,
    const int M,
    const int C6, const int C8, const int C10
>
torch::Tensor flash_decoding_allocated_buffer_multi(
    const torch::Tensor query,
    const torch::Tensor key_codes,
    const torch::Tensor key_codes_mid,
    const torch::Tensor value_codes,
    const torch::Tensor key_cents6,
    const torch::Tensor key_cents8,
    const torch::Tensor key_cents10,
    const torch::Tensor value_cents,
    const torch::Tensor key_residuals,
    const torch::Tensor value_residuals,
    const int r,
    const torch::Tensor partial_out_buffer,
    const torch::Tensor partial_lse_buffer
)
{
    const int bs = query.size(0);
    const int nh = query.size(1);
    const int nh_k = key_codes.size(1);
    const int nk = key_codes.size(2);
    const int Ls = (nk + Ns - 1) / Ns;

    auto q_reshape = query.reshape({bs, nh, 1, M, D / M}).transpose(2, 3);

    // std::cout << "q_reshape mean: " << q_reshape.to(torch::kFloat32).mean().item<float>() << std::endl;
    // std::cout << "q_reshape absmax: " << q_reshape.abs().max().item<float>() << std::endl;

    auto mean_q = q_reshape.to(torch::kFloat32).mean().item<float>();
    auto max_q = q_reshape.abs().max().item<float>();
    // std::cout << "q_reshape mean=" << mean_q << " max=" << max_q << std::endl;

    // auto ad_lut6  = at::matmul(q_reshape, key_cents6.transpose(1, 2));
    // auto ad_lut8  = at::matmul(q_reshape, key_cents8.transpose(1, 2));
    // auto ad_lut10 = at::matmul(q_reshape, key_cents10.transpose(1, 2));
    auto ad_lut6  = at::matmul(q_reshape, key_cents6.transpose(1, 2)).to(query.options().dtype(torch::kHalf)).contiguous();
    auto ad_lut8  = at::matmul(q_reshape, key_cents8.transpose(1, 2)).to(query.options().dtype(torch::kHalf)).contiguous();
    auto ad_lut10 = at::matmul(q_reshape, key_cents10.transpose(1, 2)).to(query.options().dtype(torch::kHalf)).contiguous();

    // std::cout << "q_reshape shape: " << q_reshape.sizes() << std::endl;
    // std::cout << "key_cents10 shape: " << key_cents10.sizes() << std::endl;

    // std::cout << "ad_lut10 shape: " << ad_lut10.sizes() << std::endl;
    // std::cout << "ad_lut8 shape: " << ad_lut8.sizes() << std::endl;
    // std::cout << "ad_lut6 shape: " << ad_lut6.sizes() << std::endl;

    // std::cout << ad_lut10[0][0][0][0][10].item<float>() << std::endl;
    // std::cout << ad_lut6[0][0][0][0][10].item<float>() << std::endl;
    // std::cout << ad_lut8[0][0][0][0][10].item<float>() << std::endl;

    // std::cout << "ad_lut10[0]=%f\n" << ad_lut10[0] << std::endl;
    // std::cout << "ad_lut6[0]=%f\n" << ad_lut6[0] << std::endl;
    // std::cout << "ad_lut8[0]=%f\n" << ad_lut8[0] << std::endl;   //여긴 제대로 나옴.

    //std::cout << "ad_lut10[0][0][0] = " << ad_lut10[0][0][0].item<float>() << std::endl;


    // std::cout << "ad_lut10 mean: " << ad_lut10.to(torch::kFloat32).mean().item<float>() << std::endl;
    // std::cout << "ad_lut8 mean: " << ad_lut8.to(torch::kFloat32).mean().item<float>() << std::endl;
    // std::cout << "ad_lut6 mean: " << ad_lut6.to(torch::kFloat32).mean().item<float>() << std::endl;

    
    q_reshape = torch::Tensor(); // release memory

    using cuscalar_t = typename cs::at2cu<scalar_t>::type;
    cuscalar_t* partial_out = reinterpret_cast<cuscalar_t*>(partial_out_buffer.data_ptr<scalar_t>());
    cuscalar_t* partial_lse = reinterpret_cast<cuscalar_t*>(partial_lse_buffer.data_ptr<scalar_t>());


    // 확인용 코드
    // assuming ad_lut6 is a torch::Tensor
    int64_t actual_numel = ad_lut6.numel();
    int64_t expected_numel = (int64_t)C6 * M * (D / M);

    // std::cout << "[CHECK] ad_lut6.numel() = " << actual_numel << std::endl;
    // std::cout << "[CHECK] C6*M*D/M        = " << expected_numel << std::endl;

    if (actual_numel == expected_numel)
        std::cout << "✅ LUT layout = [M, C6, D/M] (non-transposed, single-head)" << std::endl;
    else if (actual_numel == expected_numel * nh)
        std::cout << "⚠️ Layout includes per-head dimension = [H, M, C6, D/M]" << std::endl;
    else
        std::cout << "❌ Mismatch! Check LUT flattening." << std::endl;




    {
        dim3 grid(bs, nh, Ns);
        dim3 block(Lt, 1, 1);

        // flash_decoding_split_kernel_multi<
        //     cuscalar_t, u16, Ns, Lt, D, M, C6, C8, C10
        // ><<<grid, block>>>(
        //     reinterpret_cast<const cuscalar_t*>(ad_lut6.data_ptr<scalar_t>()),
        //     reinterpret_cast<const cuscalar_t*>(ad_lut8.data_ptr<scalar_t>()),
        //     reinterpret_cast<const cuscalar_t*>(ad_lut10.data_ptr<scalar_t>()),
        //     key_codes.data_ptr<u16>(),
        //     key_codes_mid.data_ptr<u8>(),
        //     value_codes.data_ptr<u8>(),
        //     reinterpret_cast<const cuscalar_t*>(value_cents.data_ptr<scalar_t>()),
        //     partial_out,
        //     partial_lse,
        //     bs, nh, nh_k, nk, Ls
        // );
        // gpuErrchk(cudaPeekAtLastError());

        
        // size_t sharedMemSize = 0;
        // sharedMemSize += Lt * sizeof(cuscalar_t);
        // sharedMemSize += D * sizeof(cuscalar_t);
        // sharedMemSize += Lt * M * sizeof(uint16_t);
        // sharedMemSize += Lt * M * sizeof(uint8_t);
        // sharedMemSize += Lt * M * sizeof(uint8_t);

        // std::cout << "[LAUNCH] grid=(" << grid.x << "," << grid.y << "," << grid.z
        // << ") block=(" << block.x << "," << block.y << "," << block.z << ")"
        // << " nh=" << nh << " Ns=" << Ns << std::endl;
        // std::cout << "[INFO] SharedMemSize = " << sharedMemSize / 1024.0 << " KB" << std::endl;

        // std::cout << "ptr check:\n"
        //   << "lut6=" << ad_lut6.data_ptr() << " "
        //   << "lut8=" << ad_lut8.data_ptr() << " "
        //   << "lut10=" << ad_lut10.data_ptr() << "\n"
        //   << "key=" << key_codes.data_ptr() << " "
        //   << "keymid=" << key_codes_mid.data_ptr() << " "
        //   << "val=" << value_codes.data_ptr() << " "
        //   << "cent=" << value_cents.data_ptr() << std::endl;

        // std::cout << "devices: "
        //         << ad_lut6.device() << ", "
        //         << key_codes.device() << ", "
        //         << value_codes.device() << std::endl;

        // std::cout << "[DEVICE CHECK] ad_lut10 device=" << ad_lut10.device() << std::endl;
        // std::cout << "[CHECK] ad_lut10 dtype=" << ad_lut10.scalar_type() << std::endl;
        
        // // Before launching flash_decoding_split_kernel_multi
        // TORCH_CHECK(partial_out.size(2) == Ns + 1, "out must have Ns+1 dimension");
        // TORCH_CHECK(partial_lse.size(2) == Ns + 1, "lse must have Ns+1 dimension");


        
        // auto ad_lut10_ = ad_lut10.contiguous();
        // const at::Half* lut10_ptr = ad_lut10_.data_ptr<at::Half>();
        // auto ad_lut8_ = ad_lut8.contiguous();
        // const at::Half* lut8_ptr = ad_lut8_.data_ptr<at::Half>();
        // auto ad_lut6_ = ad_lut6.contiguous();
        // const at::Half* lut6_ptr = ad_lut6_.data_ptr<at::Half>();
        // auto value_cents_ = value_cents.contiguous();
        // const at::Half* cents_ptr = value_cents_.data_ptr<at::Half>();
        // auto key_codes_ = key_codes.contiguous();
        // auto value_codes_ = value_codes.contiguous();

        flash_decoding_split_kernel_multi<
            cuscalar_t, u16, Ns, Lt, D, M, C6, C8, C10
        ><<<grid, block>>>(
            reinterpret_cast<const __half*>(ad_lut6.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(ad_lut8.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(ad_lut10.data_ptr<at::Half>()),
            key_codes.data_ptr<u16>(),
            key_codes_mid.data_ptr<u8>(),
            value_codes.data_ptr<u8>(),
            reinterpret_cast<const __half*>(value_cents.data_ptr<at::Half>()),
            partial_out,
            partial_lse,
            bs, nh, nh_k, nk, Ls,
            false
        );
        // cudaDeviceSynchronize();
        std::cout << "flash_decoding_split_kernel_multi finished" << std::endl;
        // std::cout << "[DEBUG] Kernel launched: flash_decoding_split_kernel_multi"
        // << " grid=(" << grid.x << "," << grid.y << "," << grid.z << ")"
        // << " block=(" << block.x << "," << block.y << "," << block.z << ")"
        // << " sharedMem=" << sharedMemSize/1024.0 << "KB"
        // << std::endl << std::flush;

        gpuErrchk(cudaPeekAtLastError());

    
    }
    ad_lut6 = torch::Tensor(); // release memory
    ad_lut8 = torch::Tensor(); // release memory
    ad_lut10 = torch::Tensor(); // release memory

	{
		dim3 residual_grid(bs, nh);
		dim3 residual_block(D, 1, 1);
		
        // 3. residual attention
		flash_decoding_residual_kernel<cuscalar_t, Ns, Lt, D><<<residual_grid, residual_block>>>(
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
        std::cout << "flash_decoding_residual_kernel finished" << std::endl;
		gpuErrchk(cudaPeekAtLastError());
	}

	// 4. Softmax Reduce: flash_decoding_reduce_kernel
    torch::Tensor out = torch::zeros({bs, nh, 1, D}, query.options());
    {
        dim3 g2(bs, nh);  // reduce_grid
        dim3 b2(D, 1, 1);  // reduce_block
        flash_decoding_reduce_kernel<cuscalar_t, Ns, D><<<g2, b2>>>(
            partial_out,
            partial_lse,
            reinterpret_cast<cuscalar_t*>(out.data_ptr<scalar_t>()),
            bs, nh
        );
        std::cout << "flash_decoding_reduce_kernel finished" << std::endl;
        gpuErrchk(cudaPeekAtLastError());
    }

    return out;
}

// ============================================================
// 6_8_10 codebooks version
// ============================================================
#define register_flash_decoding_allocated_buffer_multi(T, code_alias, Nsv, Ltv, dv, Mv, C6v, C8v, C10v) \
torch::Tensor flash_decoding_allocated_buffer_multi_##T##code_alias##_Ns##Nsv##Lt##Ltv##d##dv##M##Mv##C##C6v##C##C8v##C##C10v( \
    const torch::Tensor query, \
    const torch::Tensor key_codes, \
    const torch::Tensor key_codes_mid, \
    const torch::Tensor value_codes, \
    const torch::Tensor key_cents6, \
    const torch::Tensor key_cents8, \
    const torch::Tensor key_cents10, \
    const torch::Tensor value_cents, \
    const torch::Tensor key_residuals, \
    const torch::Tensor value_residuals, \
    const int r, \
    const torch::Tensor partial_out_buffer, \
    const torch::Tensor partial_lse_buffer \
) { \
    return flash_decoding_allocated_buffer_multi<T, code_alias, Nsv, Ltv, dv, Mv, C6v, C8v, C10v>( \
        query, key_codes, key_codes_mid, value_codes, \
        key_cents6, key_cents8, key_cents10, value_cents, \
        key_residuals, value_residuals, r, \
        partial_out_buffer, partial_lse_buffer \
    ); \
}



// // 1. flash_decoding_allocated_buffer: 1+2+3 (split+residual+reduce) kernel 호출을 위한 버퍼 할당
// template
// <
// 	typename scalar_t,
// 	typename code_t,
// 	const int Ns,
// 	const int Lt,
// 	const int d,
// 	const int M,
// 	const int C
// >
// torch::Tensor flash_decoding_allocated_buffer
// (
// 	const torch::Tensor query, // shaped (bs, nh, 1, d)
// 	const torch::Tensor key_codes, // shaped (bs, nh_k, nk, M)
// 	const torch::Tensor value_codes, // shaped (bs, nh_k, nk, M)
// 	const torch::Tensor key_cents, // shaped (M, C, d/M)
// 	const torch::Tensor value_cents, // shaped (M, C, d/M)
// 	const torch::Tensor key_residuals, // shaped (bs, nh_k, Lt, d)
// 	const torch::Tensor value_residuals, // shaped (bs, nh_k, Lt, d)
// 	const int r, // residual length, 0 < r <= Lt
// 	const torch::Tensor partial_out_buffer, // shaped (bs, nh, Ns+1, d)
// 	const torch::Tensor partial_lse_buffer // shaped (bs, nh, Ns+1)
// )
// {
// 	const int bs = query.size(0);
// 	const int nh = query.size(1);
// 	const int nh_k = key_codes.size(1);
// 	const int nk = key_codes.size(2);

// 	const int Ls = (nk + Ns - 1) / Ns; // number of key_codes and value_codes inside a split.

// 	// compute ad_lut, shaped (bs, nh, M, 1, C). Could also be implemented as a custom CUDA kernel.
// 	// but come on, this is just a simple matmul. torch handles it well.
// 	auto query_reshaped = query.reshape({bs, nh, 1, M, d/M}).transpose(2, 3);
// 	auto ad_lut = at::matmul(query_reshaped, key_cents.transpose(1, 2));
// 	query_reshaped = torch::Tensor(); // release memory

// 	// convert torch type to cuda type
// 	using cuscalar_t = typename cs::at2cu<scalar_t>::type;

// 	// get pointer to partial_out, partial_lse
// 	cuscalar_t *partial_out = reinterpret_cast<cuscalar_t*>(partial_out_buffer.data_ptr<scalar_t>());
// 	cuscalar_t *partial_lse = reinterpret_cast<cuscalar_t*>(partial_lse_buffer.data_ptr<scalar_t>());

// 	// Fill partial_out[:, :, :Ns] and partial_lse[:, :, :Ns]
// 	{
// 		dim3 split_grid(bs, nh, Ns);
// 		dim3 split_block(Lt, 1, 1);
		
// 		flash_decoding_split_kernel<cuscalar_t, code_t, Ns, Lt, d, M, C><<<split_grid, split_block>>>(
// 			reinterpret_cast<const cuscalar_t*>(ad_lut.data_ptr<scalar_t>()),
// 			key_codes.data_ptr<code_t>(),
// 			value_codes.data_ptr<code_t>(),
// 			reinterpret_cast<const cuscalar_t*>(value_cents.data_ptr<scalar_t>()),
// 			partial_out,
// 			partial_lse,
// 			bs,
// 			nh,
// 			nh_k,
// 			nk,
// 			Ls
// 		);
		
// 		gpuErrchk(cudaPeekAtLastError());
// 	}
// 	ad_lut = torch::Tensor(); // release memory

// 	// Fill partial_out[:, :, -1] and partial_lse[:, :, -1]
// 	{
// 		dim3 residual_grid(bs, nh);
// 		dim3 residual_block(d, 1, 1);
// 		// constexpr int DEN = sizeof(float) / sizeof(cuscalar_t); // scalar density, for example, float -> 1, half -> 2
// 		flash_decoding_residual_kernel<cuscalar_t, Ns, Lt, d><<<residual_grid, residual_block>>>(
// 			reinterpret_cast<const cuscalar_t*>(query.data_ptr<scalar_t>()),
// 			reinterpret_cast<const cuscalar_t*>(key_residuals.data_ptr<scalar_t>()),
// 			reinterpret_cast<const cuscalar_t*>(value_residuals.data_ptr<scalar_t>()),
// 			r,
// 			partial_out,
// 			partial_lse,
// 			bs,
// 			nh,
// 			nh_k
// 		);

// 		gpuErrchk(cudaPeekAtLastError());
// 	}
		
// 	// Reduce partial_out and partial_lse to out
// 	torch::Tensor out = torch::zeros({bs, nh, 1, d}, query.options());
// 	{
// 		dim3 reduce_grid(bs, nh);
// 		dim3 reduce_block(d, 1, 1);
		
// 		flash_decoding_reduce_kernel<cuscalar_t, Ns, d><<<reduce_grid, reduce_block>>>(
// 			partial_out,
// 			partial_lse,
// 			reinterpret_cast<cuscalar_t*>(out.data_ptr<scalar_t>()),
// 			bs,
// 			nh
// 		);
		
// 		gpuErrchk(cudaPeekAtLastError());
// 	}
// 	return out;
// }





// // ============================================================================
// // Multi-Codebook version: 6bit + 8bit + 10bit (packed uint16)
// // ============================================================================



// template<
//     typename scalar_t,
//     typename code_t,
//     const int Ns,
//     const int Lt,
//     const int D,   
//     const int Mv,
//     const int C6, const int C8, const int C10
// >
// torch::Tensor flash_decoding_allocated_buffer_multi(
// 	const torch::Tensor query,          // [bs, nh, 1, d]
// 	const torch::Tensor key_codes,      // [bs, nh_k, nk, M], uint16 (10+6bit packed)
// 	const torch::Tensor key_codes_mid,  // [bs, nh_k, nk, M], uint8
// 	const torch::Tensor value_codes,    // [bs, nh_k, nk, M], uint8 (단일 코드북)
// 	const torch::Tensor key_cents6,     // [8, 64, 4]
// 	const torch::Tensor key_cents8,     // [16, 256, 4]
// 	const torch::Tensor key_cents10,    // [8, 1024, 4]
// 	const torch::Tensor value_cents,    // [M, C, d/M]
// 	const torch::Tensor key_residuals,
// 	const torch::Tensor value_residuals,
// 	const int r,
// 	const torch::Tensor partial_out_buffer,
// 	const torch::Tensor partial_lse_buffer
// )
// {
// 	const int bs   = query.size(0);
// 	const int nh   = query.size(1);
// 	const int nh_k = key_codes.size(1);
// 	const int nk   = key_codes.size(2);
// 	const int d_runtime  = query.size(-1); 
// 	const int M_runtime  = 32;             
// 	const int Ls   = (nk + Ns - 1) / Ns;

// 	// 1️⃣ query를 [bs, nh, M, d/M]으로 reshape
// 	auto q_reshape = query.reshape({bs, nh, 1, M, d/M}).transpose(2, 3); // [bs, nh, M, 1, d/M]

// 	// 2️⃣ Tier별 group index 정의
// 	std::vector<int64_t> low_groups  = {0,1,2,3,16,17,18,19};
// 	std::vector<int64_t> mid_groups  = {4,5,6,7,8,9,10,11,20,21,22,23,24,25,26,27};
// 	std::vector<int64_t> high_groups = {12,13,14,15,28,29,30,31};

// 	auto low_idx  = torch::tensor(low_groups,  torch::dtype(torch::kLong).device(query.device()));
// 	auto mid_idx  = torch::tensor(mid_groups,  torch::dtype(torch::kLong).device(query.device()));
// 	auto high_idx = torch::tensor(high_groups, torch::dtype(torch::kLong).device(query.device()));

// 	// 3️⃣ Tier별 query subset과 codebook matmul
// 	auto ad_lut6  = at::matmul(q_reshape.index({torch::indexing::Slice(), torch::indexing::Slice(), low_idx}),
// 										key_cents6.transpose(1, 2));   // [bs, nh, 8, 1, 64]
// 	auto ad_lut8  = at::matmul(q_reshape.index({torch::indexing::Slice(), torch::indexing::Slice(), mid_idx}),
// 										key_cents8.transpose(1, 2));   // [bs, nh, 16, 1, 256]
// 	auto ad_lut10 = at::matmul(q_reshape.index({torch::indexing::Slice(), torch::indexing::Slice(), high_idx}),
// 										key_cents10.transpose(1, 2));  // [bs, nh, 8, 1, 1024]

// 	q_reshape = torch::Tensor(); // release

// 	// 4️⃣ dtype alias
// 	using cuscalar_t = typename cs::at2cu<scalar_t>::type;

// 	cuscalar_t *partial_out = reinterpret_cast<cuscalar_t*>(partial_out_buffer.data_ptr<scalar_t>());
// 	cuscalar_t *partial_lse = reinterpret_cast<cuscalar_t*>(partial_lse_buffer.data_ptr<scalar_t>());

// 	// 5️⃣ Split kernel launch
// 	{
// 		 dim3 split_grid(bs, nh, Ns);
// 		 dim3 split_block(Lt, 1, 1);
// 		 flash_decoding_split_kernel_multi<
// 			  cuscalar_t, u16, Ns, Lt, d, M,
// 			  64, 256, 1024   // C6, C8, C10
// 		 ><<<split_grid, split_block>>>(
// 			  reinterpret_cast<const cuscalar_t*>(ad_lut6.data_ptr<scalar_t>()),
// 			  reinterpret_cast<const cuscalar_t*>(ad_lut8.data_ptr<scalar_t>()),
// 			  reinterpret_cast<const cuscalar_t*>(ad_lut10.data_ptr<scalar_t>()),
// 			  key_codes.data_ptr<u16>(),
// 			  key_codes_mid.data_ptr<u8>(),
// 			  value_codes.data_ptr<u8>(),
// 			  reinterpret_cast<const cuscalar_t*>(value_cents.data_ptr<scalar_t>()),
// 			  partial_out, partial_lse,
// 			  bs, nh, nh_k, nk, Ls
// 		 );
// 		 gpuErrchk(cudaPeekAtLastError());
// 	}

//     // === 6️⃣ Reduce kernel (기존 그대로)
//     torch::Tensor out = torch::zeros({bs, nh, 1, d}, query.options());
//     {
//         dim3 reduce_grid(bs, nh);
//         dim3 reduce_block(d, 1, 1);
//         flash_decoding_reduce_kernel<cuscalar_t, Ns, d><<<reduce_grid, reduce_block>>>(
//             partial_out,
//             partial_lse,
//             reinterpret_cast<cuscalar_t*>(out.data_ptr<scalar_t>()),
//             bs, nh
//         );
//         gpuErrchk(cudaPeekAtLastError());
//     }

//     return out;
// }


/*
template<
    typename scalar_t,
    typename code_t,
    const int Ns,
    const int Lt,
    const int D,       
    const int Mv,      
    const int C6, const int C8, const int C10
>
torch::Tensor flash_decoding_allocated_buffer_multi(
    const torch::Tensor query,          // [bs, nh, 1, d]
    const torch::Tensor key_codes,      // [bs, nh_k, nk, M], uint16 (10+6bit packed)
    const torch::Tensor key_codes_mid,  // [bs, nh_k, nk, M], uint8
    const torch::Tensor value_codes,    // [bs, nh_k, nk, M], uint8
    const torch::Tensor key_cents6,     // [8, 64, 4]
    const torch::Tensor key_cents8,     // [16, 256, 4]
    const torch::Tensor key_cents10,    // [8, 1024, 4]
    const torch::Tensor value_cents,    // [Mv, C, D/Mv]
    const torch::Tensor key_residuals,
    const torch::Tensor value_residuals,
    const int r,
    const torch::Tensor partial_out_buffer,
    const torch::Tensor partial_lse_buffer
)
{
    // -----------------------------
    // 기본 shape 변수
    // -----------------------------
    const int bs   = query.size(0);
    const int nh   = query.size(1);
    const int nh_k = key_codes.size(1);
    const int nk   = key_codes.size(2);
    const int d_runtime = query.size(-1);   
    const int M_runtime = 32;               
    const int Ls = (nk + Ns - 1) / Ns;

    // -----------------------------
    // 1️⃣ query reshape
    // -----------------------------
    auto q_reshape = query.reshape({bs, nh, 1, M_runtime, d_runtime / M_runtime})
                           .transpose(2, 3); // [bs, nh, M, 1, d/M]

    // -----------------------------
    // 2️⃣ Tier별 group index
    // -----------------------------
    std::vector<int64_t> low_groups  = {0,1,2,3,16,17,18,19};
    std::vector<int64_t> mid_groups  = {4,5,6,7,8,9,10,11,20,21,22,23,24,25,26,27};
    std::vector<int64_t> high_groups = {12,13,14,15,28,29,30,31};

    auto low_idx  = torch::tensor(low_groups,  torch::dtype(torch::kLong).device(query.device()));
    auto mid_idx  = torch::tensor(mid_groups,  torch::dtype(torch::kLong).device(query.device()));
    auto high_idx = torch::tensor(high_groups, torch::dtype(torch::kLong).device(query.device()));

    // -----------------------------
    // 3️⃣ Tier별 LUT 계산
    // -----------------------------
    auto ad_lut6  = at::matmul(q_reshape.index({torch::indexing::Slice(), torch::indexing::Slice(), low_idx}),
                                key_cents6.transpose(1, 2));   // [bs, nh, 8, 1, 64]
    auto ad_lut8  = at::matmul(q_reshape.index({torch::indexing::Slice(), torch::indexing::Slice(), mid_idx}),
                                key_cents8.transpose(1, 2));   // [bs, nh, 16, 1, 256]
    auto ad_lut10 = at::matmul(q_reshape.index({torch::indexing::Slice(), torch::indexing::Slice(), high_idx}),
                                key_cents10.transpose(1, 2));  // [bs, nh, 8, 1, 1024]

    q_reshape = torch::Tensor(); // release

    ad_lut6 = ad_lut6.contiguous();
    ad_lut8 = ad_lut8.contiguous();
    ad_lut10 = ad_lut10.contiguous();

    // -----------------------------
    // 4️⃣ dtype alias
    // -----------------------------
    using cuscalar_t = typename cs::at2cu<scalar_t>::type;

    cuscalar_t* partial_out = reinterpret_cast<cuscalar_t*>(partial_out_buffer.data_ptr<scalar_t>());
    cuscalar_t* partial_lse = reinterpret_cast<cuscalar_t*>(partial_lse_buffer.data_ptr<scalar_t>());

    // -----------------------------
    // 5️⃣ Split kernel launch
    // -----------------------------
    {
        dim3 split_grid(bs, nh, Ns);
        dim3 split_block(Lt, 1, 1);

        flash_decoding_split_kernel_multi<
            cuscalar_t, u16, Ns, Lt, D, Mv, C6, C8, C10
        ><<<split_grid, split_block>>>(
            reinterpret_cast<const cuscalar_t*>(ad_lut6.data_ptr<scalar_t>()),
            reinterpret_cast<const cuscalar_t*>(ad_lut8.data_ptr<scalar_t>()),
            reinterpret_cast<const cuscalar_t*>(ad_lut10.data_ptr<scalar_t>()),
            key_codes.data_ptr<u16>(),
            key_codes_mid.data_ptr<u8>(),
            value_codes.data_ptr<u8>(),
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

    // -----------------------------
    // 6️⃣ Reduce kernel (기존 동일)
    // -----------------------------
    torch::Tensor out = torch::zeros({bs, nh, 1, d_runtime}, query.options());
    {
        dim3 reduce_grid(bs, nh);
        dim3 reduce_block(D, 1, 1);  
        flash_decoding_reduce_kernel<cuscalar_t, Ns, D><<<reduce_grid, reduce_block>>>(
            partial_out,
            partial_lse,
            reinterpret_cast<cuscalar_t*>(out.data_ptr<scalar_t>()),
            bs, nh
        );
        gpuErrchk(cudaPeekAtLastError());
    }

    return out;
}
*/
// template<
//     typename scalar_t,
//     typename code_t,
//     const int Ns,
//     const int Lt,
//     const int D,
//     const int Mv,
//     const int C6, const int C8, const int C10
// >
// torch::Tensor flash_decoding_allocated_buffer_multi(
//     const torch::Tensor query,          // [bs, nh, 1, d]
//     const torch::Tensor key_codes,      // [bs, nh_k, nk, M], uint16 (10+6bit packed)
//     const torch::Tensor key_codes_mid,  // [bs, nh_k, nk, M], uint8
//     const torch::Tensor value_codes,    // [bs, nh_k, nk, M], uint8
//     const torch::Tensor key_cents6,     // [M, 64, d/M]
//     const torch::Tensor key_cents8,     // [M, 256, d/M]
//     const torch::Tensor key_cents10,    // [M, 1024, d/M]
//     const torch::Tensor value_cents,    // [Mv, C, D/Mv]
//     const torch::Tensor key_residuals,
//     const torch::Tensor value_residuals,
//     const int r,
//     const torch::Tensor partial_out_buffer,
//     const torch::Tensor partial_lse_buffer
// )
// {
//     const int bs   = query.size(0);
//     const int nh   = query.size(1);
//     const int nh_k = key_codes.size(1);
//     const int nk   = key_codes.size(2);
//     const int d_runtime = query.size(-1);
//     const int M = 32;
//     const int Ls = (nk + Ns - 1) / Ns;
//     const int d_per_sub = d_runtime / M;

//     // -----------------------------
//     // ✅ Query reshape
//     // -----------------------------
//     auto q_reshape = query.reshape({bs, nh, 1, M, d_per_sub})
//                            .transpose(2, 3)
//                            .contiguous(); // [bs, nh, M, 1, d/M]

//     // -----------------------------
//     // ✅ LUT per tier
//     // -----------------------------
//     auto ad_lut6  = at::matmul(q_reshape, key_cents6.transpose(1, 2));   // [bs, nh, M, 1, 64]
//     auto ad_lut8  = at::matmul(q_reshape, key_cents8.transpose(1, 2));   // [bs, nh, M, 1, 256]
//     auto ad_lut10 = at::matmul(q_reshape, key_cents10.transpose(1, 2));  // [bs, nh, M, 1, 1024]

//     ad_lut6 = ad_lut6.contiguous();
//     ad_lut8 = ad_lut8.contiguous();
//     ad_lut10 = ad_lut10.contiguous();

//     using cuscalar_t = typename cs::at2cu<scalar_t>::type;
//     cuscalar_t* partial_out = reinterpret_cast<cuscalar_t*>(partial_out_buffer.data_ptr<scalar_t>());
//     cuscalar_t* partial_lse = reinterpret_cast<cuscalar_t*>(partial_lse_buffer.data_ptr<scalar_t>());

//     // -----------------------------
//     // ✅ Kernel launch
//     // -----------------------------
//     const int threads_per_block = std::min(Lt, 128);
//     dim3 grid(bs, nh, Ns);
//     dim3 block(threads_per_block, 1, 1);

//     flash_decoding_split_kernel_multi<
//         cuscalar_t, u16, Ns, Lt, D, Mv, C6, C8, C10
//     ><<<grid, block>>>(
//         reinterpret_cast<const cuscalar_t*>(ad_lut6.data_ptr<scalar_t>()),
//         reinterpret_cast<const cuscalar_t*>(ad_lut8.data_ptr<scalar_t>()),
//         reinterpret_cast<const cuscalar_t*>(ad_lut10.data_ptr<scalar_t>()),
//         key_codes.data_ptr<u16>(),
//         key_codes_mid.data_ptr<u8>(),
//         value_codes.data_ptr<u8>(),
//         reinterpret_cast<const cuscalar_t*>(value_cents.data_ptr<scalar_t>()),
//         partial_out,
//         partial_lse,
//         bs,
//         nh,
//         nh_k,
//         nk,
//         Ls
//     );
//     gpuErrchk(cudaPeekAtLastError());
//     gpuErrchk(cudaDeviceSynchronize());

//     // -----------------------------
//     // ✅ Reduce
//     // -----------------------------
//     torch::Tensor out = torch::zeros({bs, nh, 1, d_runtime}, query.options());
//     {
//         dim3 g2(bs, nh);
//         dim3 b2(std::min(D, 256), 1, 1);
//         flash_decoding_reduce_kernel<cuscalar_t, Ns, D><<<g2, b2>>>(
//             partial_out,
//             partial_lse,
//             reinterpret_cast<cuscalar_t*>(out.data_ptr<scalar_t>()),
//             bs, nh
//         );
//         gpuErrchk(cudaPeekAtLastError());
//     }

//     return out;
// }






//지금 코드(flash_decoding_allocated_buffer_multi)에서는
// query가 모든 tier codebook과 곱해지지만, 커널에서 m별로 tier를 구분해 맞는 LUT만 사용하므로 정상 동작은 한다.

// key_cents6  → torch.zeros([32, 64, 4]);   # 실제 8개만 유효
// key_cents8  → torch.zeros([32, 256, 4]);  # 실제 16개만 유효
// key_cents10 → torch.zeros([32, 1024, 4]); # 실제 8개만 유효
// 즉, 모든 codebook tensor가 M=32로 “채워져 있음”
// → 따라서 query의 [M=32]과 곱셈 가능
// → 커널에서 if (m ∈ tier) 조건으로 필요한 부분만 읽음
// → 나머지는 dummy entry.

// #define register_flash_decoding_allocated_buffer(T, code_alias, Nsv, Ltv, dv, Mv, Cv) \
// 	torch::Tensor flash_decoding_allocated_buffer_##T##code_alias##_Ns##Nsv##Lt##Ltv##d##dv##M##Mv##C##Cv( \
// 		const torch::Tensor query, \
// 		const torch::Tensor key_codes, \
// 		const torch::Tensor value_codes, \
// 		const torch::Tensor key_cents, \
// 		const torch::Tensor value_cents, \
// 		const torch::Tensor key_residuals, \
// 		const torch::Tensor value_residuals, \
// 		const int r, \
// 		const torch::Tensor partial_out_buffer, \
// 		const torch::Tensor partial_lse_buffer \
// 	) { \
// 		return flash_decoding_allocated_buffer<T, code_alias, Nsv, Ltv, dv, Mv, Cv>( \
// 			query, \
// 			key_codes, \
// 			value_codes, \
// 			key_cents, \
// 			value_cents, \
// 			key_residuals, \
// 			value_residuals, \
// 			r, \
// 			partial_out_buffer, \
// 			partial_lse_buffer \
// 		); \
// }


// // ============================================================
// // 6_8_10 codebooks version
// // ============================================================
// #define register_flash_decoding_allocated_buffer_multi(T, code_alias, Nsv, Ltv, dv, Mv, C6v, C8v, C10v) \
// torch::Tensor flash_decoding_allocated_buffer_multi_##T##code_alias##_Ns##Nsv##Lt##Ltv##d##dv##M##Mv( \
//     const torch::Tensor query, \
//     const torch::Tensor key_codes, \
//     const torch::Tensor key_codes_mid, \
//     const torch::Tensor value_codes, \
//     const torch::Tensor key_cents6, \
//     const torch::Tensor key_cents8, \
//     const torch::Tensor key_cents10, \
//     const torch::Tensor value_cents, \
//     const torch::Tensor key_residuals, \
//     const torch::Tensor value_residuals, \
//     const int r, \
//     const torch::Tensor partial_out_buffer, \
//     const torch::Tensor partial_lse_buffer \
// ) { \
//     return flash_decoding_allocated_buffer_multi<T, code_alias, Nsv, Ltv, dv, Mv, C6v, C8v, C10v>( \
//         query, key_codes, key_codes_mid, value_codes, \
//         key_cents6, key_cents8, key_cents10, value_cents, \
//         key_residuals, value_residuals, r, \
//         partial_out_buffer, partial_lse_buffer \
//     ); \
// }
