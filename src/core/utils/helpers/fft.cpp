/*
 * Copyright (c) 2019-2020, 2026 Arm Limited.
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
#include "src/core/utils/helpers/fft.h"

#include <cstddef>
#include <limits>

namespace arm_compute
{
namespace helpers
{
namespace fft
{
std::vector<unsigned int> decompose_stages(unsigned int N, const std::set<unsigned int> &supported_factors)
{
    std::vector<unsigned int> stages;
    unsigned int              res = N;

    // Early exit if no supported factors are provided
    if (supported_factors.empty())
    {
        return stages;
    }

    // Create reverse iterator (Start decomposing from the larger supported factors)
    auto rfactor_it = supported_factors.rbegin();

    // Decomposition step
    while (res != 0)
    {
        const unsigned int factor = *rfactor_it;
        if (0 == (res % factor) && res >= factor)
        {
            stages.push_back(factor);
            res /= factor;
        }
        else
        {
            ++rfactor_it;
            if (rfactor_it == supported_factors.rend())
            {
                if (res > 1)
                {
                    // Couldn't decompose with given factors
                    stages.clear();
                    return stages;
                }
                else
                {
                    res = 0;
                }
            }
        }
    }

    return stages;
}

std::vector<unsigned int> digit_reverse_indices(unsigned int N, const std::vector<unsigned int> &fft_stages)
{
    if (N == 0)
    {
        return {};
    }

    struct Digit
    {
        unsigned int radix;
        unsigned int stride;
        unsigned int value;
    };

    // Each effective radix divides the length by at least two.
    Digit       digits[std::numeric_limits<unsigned int>::digits];
    std::size_t digit_count = 0;

    unsigned int remaining = N;
    for (unsigned int radix : fft_stages)
    {
        if (radix == 1)
        {
            continue;
        }
        if (radix == 0 || remaining % radix != 0)
        {
            return {};
        }

        remaining /= radix;
        digits[digit_count++] = {radix, remaining, 0};
    }
    if (remaining != 1)
    {
        return {};
    }

    std::vector<unsigned int> idx_digit_reverse(N);
    unsigned int              reversed = 0;

    // Advance the mixed-radix counter, updating the reversed index on carries.
    for (unsigned int n = 1; n < N; ++n)
    {
        for (std::size_t stage = 0; stage < digit_count; ++stage)
        {
            auto &digit = digits[stage];
            if (++digit.value < digit.radix)
            {
                reversed += digit.stride;
                break;
            }

            digit.value = 0;
            reversed -= (digit.radix - 1) * digit.stride;
        }

        idx_digit_reverse[n] = reversed;
    }

    return idx_digit_reverse;
}
} // namespace fft
} // namespace helpers
} // namespace arm_compute
