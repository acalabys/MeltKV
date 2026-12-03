#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <omp.h>
#include <torch/extension.h>
//#include <torch/extension.h>
//#include <vector>
//#include <iostream>

using u8 = uint8_t;
using u16 = uint16_t;
using f16 = at::Half;
// using f32 = float;

/* #define declare_flash_decoding_allocated_buffer(T, code_alias, Nsv, Ltv, dv, Mv, Cv) \
	torch::Tensor flash_decoding_allocated_buffer_##T##code_alias##_Ns##Nsv##Lt##Ltv##d##dv##M##Mv##C##Cv( \
		const torch::Tensor query, \f16
		const torch::Tensor key_codes, \
		const torch::Tensor value_codes, \
		const torch::Tensor key_cents, \
		const torch::Tensor value_cents, \
		const torch::Tensor key_residuals, \
		const torch::Tensor value_residuals, \
		const int r, \
		const torch::Tensor partial_out_buffer, \
		const torch::Tensor partial_lse_buffer \
	)
*/

	/*
#define declare_flash_decoding_allocated_buffer_multi(T, code_alias, Nsv, Ltv, dv, Mv) \
	torch::Tensor flash_decoding_allocated_buffer_multi_##T##code_alias##_Ns##Nsv##Lt##Ltv##d##dv##M##Mv( \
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
	);	*/


/*
#define declare_flash_decoding_allocated_buffer_multi(T, code_alias, Nsv, Ltv, dv, Mv, C6v, C8v, C10v) \
torch::Tensor flash_decoding_allocated_buffer_multi_##T##code_alias##_Ns##Nsv##Lt##Ltv##d##dv##M##Mv( \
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
)
*/

#define declare_flash_decoding_allocated_buffer_multi(T, code_alias, Nsv, Ltv, dv, Mv, C6v, C8v, C10v) \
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
)
