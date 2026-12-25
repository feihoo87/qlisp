#ifndef QLISP_BIT_COUNT_H
#define QLISP_BIT_COUNT_H

#include <stdint.h>
#if defined(_MSC_VER) && defined(_M_X64) && defined(__AVX__)
#include <intrin.h>
#endif

/* Both Pauli extensions operate on full 64-bit words. Let the compiler
 * select POPCNT when available, with a portable fallback for other targets. */
static inline unsigned int bit_count(uint64_t n)
{
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned int)__builtin_popcountll(n);
#elif defined(_MSC_VER) && defined(_M_X64) && defined(__AVX__)
    return (unsigned int)__popcnt64(n);
#else
    unsigned int count = 0;
    while (n) {
        n &= n - 1;
        ++count;
    }
    return count;
#endif
}

#endif
