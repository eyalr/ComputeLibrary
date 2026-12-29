/*
 * Copyright (c) 2019-2021, 2025 Arm Limited.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#include "src/core/NEON/kernels/NEFFTDigitReverseKernel.h"

#include "arm_compute/core/ITensor.h"
#include "arm_compute/core/TensorInfo.h"
#include "arm_compute/core/Types.h"
#include "arm_compute/core/Validate.h"
#include "arm_compute/core/Window.h"

#include "src/core/CPP/Validate.h"
#include "src/core/helpers/AutoConfiguration.h"
#include "src/core/helpers/WindowHelpers.h"

#include <arm_neon.h>
#include <set>

namespace arm_compute
{
namespace
{
Status validate_arguments(const ITensorInfo               *input,
                          const ITensorInfo               *output,
                          const ITensorInfo               *idx,
                          const FFTDigitReverseKernelInfo &config)
{
    ARM_COMPUTE_RETURN_ERROR_ON(input->data_type() != DataType::F32);
    ARM_COMPUTE_RETURN_ERROR_ON(input->num_channels() > 2);
    ARM_COMPUTE_RETURN_ERROR_ON_DATA_TYPE_CHANNEL_NOT_IN(idx, 1, DataType::U32);
    ARM_COMPUTE_RETURN_ERROR_ON(std::set<unsigned int>({0, 1}).count(config.axis) == 0);
    ARM_COMPUTE_RETURN_ERROR_ON(input->tensor_shape()[config.axis] != idx->tensor_shape().x());
    ARM_COMPUTE_RETURN_ERROR_ON_SIZE_UNSUPPORTED(input, idx);

    // Checks performed when output is configured
    if ((output != nullptr) && (output->total_size() != 0))
    {
        ARM_COMPUTE_RETURN_ERROR_ON_SIZE_UNSUPPORTED(output);
        ARM_COMPUTE_RETURN_ERROR_ON(output->num_channels() != 2);
        ARM_COMPUTE_RETURN_ERROR_ON_MISMATCHING_SHAPES(input, output);
        ARM_COMPUTE_RETURN_ERROR_ON_MISMATCHING_DATA_TYPES(input, output);
    }
    else
    {
        const auto output_info = TensorInfo(input->tensor_shape(), 2, input->data_type());
        ARM_COMPUTE_RETURN_ERROR_ON_SIZE_UNSUPPORTED(&output_info);
    }

    return Status{};
}

std::pair<Status, Window> validate_and_configure_window(ITensorInfo                     *input,
                                                        ITensorInfo                     *output,
                                                        ITensorInfo                     *idx,
                                                        const FFTDigitReverseKernelInfo &config)
{
    ARM_COMPUTE_UNUSED(idx, config);

    auto_init_if_empty(*output, input->clone()->set_num_channels(2));

    Window win = calculate_max_window(*input, Steps());

    return std::make_pair(Status{}, win);
}
} // namespace

NEFFTDigitReverseKernel::NEFFTDigitReverseKernel() : _func(nullptr), _input(nullptr), _output(nullptr), _idx(nullptr)
{
}

void NEFFTDigitReverseKernel::configure(const ITensor                   *input,
                                        ITensor                         *output,
                                        const ITensor                   *idx,
                                        const FFTDigitReverseKernelInfo &config)
{
    ARM_COMPUTE_ERROR_ON_NULLPTR(input, output, idx);
    ARM_COMPUTE_ERROR_THROW_ON(validate_arguments(input->info(), output->info(), idx->info(), config));

    _input  = input;
    _output = output;
    _idx    = idx;

    const size_t axis             = config.axis;
    const bool   is_conj          = config.conjugate;
    const bool   is_input_complex = (input->info()->num_channels() == 2);

    // Configure kernel window
    auto win_config = validate_and_configure_window(input->info(), output->info(), idx->info(), config);
    ARM_COMPUTE_ERROR_THROW_ON(win_config.first);
    INEKernel::configure(win_config.second);

    if (axis == 0)
    {
        if (is_input_complex)
        {
            if (is_conj)
            {
                _func = &NEFFTDigitReverseKernel::digit_reverse_kernel_axis_0<true, true>;
            }
            else
            {
                _func = &NEFFTDigitReverseKernel::digit_reverse_kernel_axis_0<true, false>;
            }
        }
        else
        {
            _func = &NEFFTDigitReverseKernel::digit_reverse_kernel_axis_0<false, false>;
        }
    }
    else if (axis == 1)
    {
        if (is_input_complex)
        {
            if (is_conj)
            {
                _func = &NEFFTDigitReverseKernel::digit_reverse_kernel_axis_1<true, true>;
            }
            else
            {
                _func = &NEFFTDigitReverseKernel::digit_reverse_kernel_axis_1<true, false>;
            }
        }
        else
        {
            _func = &NEFFTDigitReverseKernel::digit_reverse_kernel_axis_1<false, false>;
        }
    }
    else
    {
        ARM_COMPUTE_ERROR("Not supported");
    }
}

Status NEFFTDigitReverseKernel::validate(const ITensorInfo               *input,
                                         const ITensorInfo               *output,
                                         const ITensorInfo               *idx,
                                         const FFTDigitReverseKernelInfo &config)
{
    ARM_COMPUTE_RETURN_ON_ERROR(validate_arguments(input, output, idx, config));
    ARM_COMPUTE_RETURN_ON_ERROR(
        validate_and_configure_window(input->clone().get(), output->clone().get(), idx->clone().get(), config).first);
    return Status{};
}

template <bool is_input_complex, bool is_conj>
void NEFFTDigitReverseKernel::digit_reverse_kernel_axis_0(const Window &window)
{
    const size_t N = _input->info()->dimension(0);

    const auto *indices = reinterpret_cast<const uint32_t *>(_idx->ptr_to_element(Coordinates(0)));

    // Input/output iterators
    Window slice = window;
    slice.set(0, Window::DimX);
    Iterator in(_input, slice);
    Iterator out(_output, slice);

    // Stage the output row so an in-place shuffle cannot overwrite unread samples.
    std::vector<float> buffer_row_out(2 * N);

    execute_window_loop(
        slice,
        [&](const Coordinates &)
        {
            const auto *row = reinterpret_cast<const float *>(in.ptr());
            if (is_input_complex)
            {
                for (size_t x = 0; x < 2 * N; x += 2)
                {
                    size_t idx            = indices[x / 2];
                    buffer_row_out[x]     = row[2 * idx];
                    buffer_row_out[x + 1] = (is_conj ? -row[2 * idx + 1] : row[2 * idx + 1]);
                }
            }
            else
            {
                for (size_t x = 0; x < N; ++x)
                {
                    size_t idx            = indices[x];
                    buffer_row_out[2 * x] = row[idx];
                }
            }

            // Copy back
            memcpy(reinterpret_cast<float *>(out.ptr()), buffer_row_out.data(), 2 * N * sizeof(float));
        },
        in, out);
}

template <bool is_input_complex, bool is_conj>
void NEFFTDigitReverseKernel::digit_reverse_kernel_axis_1(const Window &window)
{
    const size_t Nx = _input->info()->dimension(0);

    const auto *indices = reinterpret_cast<const uint32_t *>(_idx->ptr_to_element(Coordinates(0)));

    // Output iterator
    Window slice = window;
    slice.set(0, Window::DimX);
    Iterator out(_output, slice);

    const auto &strides = _input->info()->strides_in_bytes();
    const auto *input   = _input->buffer() + _input->info()->offset_first_element_in_bytes();

    execute_window_loop(
        slice,
        [&](const Coordinates &id)
        {
            const size_t y_shuffled = indices[id.y()];
            size_t       offset     = y_shuffled * strides[1];
            for (size_t dim = 2; dim < Coordinates::num_max_dimensions; ++dim)
            {
                offset += id[dim] * strides[dim];
            }
            const auto *in_ptr  = reinterpret_cast<const float *>(input + offset);
            auto       *out_ptr = reinterpret_cast<float *>(out.ptr());

            if (is_input_complex && !is_conj)
            {
                memcpy(out_ptr, in_ptr, 2 * Nx * sizeof(float));
                return;
            }

            const auto zero = vdupq_n_f32(0.f);
            size_t     x    = 0;
            for (; x + 4 <= Nx; x += 4)
            {
                float32x4x2_t values;
                if (is_input_complex)
                {
                    values        = vld2q_f32(in_ptr + 2 * x);
                    values.val[1] = vnegq_f32(values.val[1]);
                }
                else
                {
                    values = {vld1q_f32(in_ptr + x), zero};
                }
                vst2q_f32(out_ptr + 2 * x, values);
            }
            for (; x < Nx; ++x)
            {
                out_ptr[2 * x]     = in_ptr[is_input_complex ? 2 * x : x];
                out_ptr[2 * x + 1] = is_input_complex ? -in_ptr[2 * x + 1] : 0.f;
            }
        },
        out);
}

void NEFFTDigitReverseKernel::run(const Window &window, const ThreadInfo &info)
{
    ARM_COMPUTE_ERROR_ON_UNCONFIGURED_KERNEL(this);
    ARM_COMPUTE_ERROR_ON_INVALID_SUBWINDOW(INEKernel::window(), window);
    ARM_COMPUTE_UNUSED(info);
    (this->*_func)(window);
}

} // namespace arm_compute
