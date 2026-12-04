#include "FastClusterWrapper.h"

#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <new>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef fc_isnan
#define fc_isnan(X) ((X) != (X))
#endif

#if defined(__clang__) && defined(__has_warning)
#if __has_warning("-W#pragma-messages")
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-W#pragma-messages"
#define FASTCLUSTER_POP_PRAGMA_MESSAGES 1
#endif
#endif

#include "fastcluster_internal.hpp"

#if defined(FASTCLUSTER_POP_PRAGMA_MESSAGES)
#pragma clang diagnostic pop
#undef FASTCLUSTER_POP_PRAGMA_MESSAGES
#endif

namespace {

// Squared Euclidean distance with 8 independent accumulators (4 × float64x2 NEON
// lanes on ARM64; named scalar registers elsewhere). On `__aarch64__`, every
// multiply-add (both NEON main loop and `< 8` tail) is explicitly fused via
// `vfmaq_f64` / `__builtin_fma`, so outputs are independent of `-ffp-contract`.
// The non-ARM64 scalar branch fuses only when the compiler contracts, matching base.
inline t_float squaredDistance(const t_float *pi, const t_float *pj, const t_index dimension) noexcept {
    const size_t dim = static_cast<size_t>(dimension);
#if defined(__aarch64__)
    float64x2_t v0 = vdupq_n_f64(0.0);
    float64x2_t v1 = vdupq_n_f64(0.0);
    float64x2_t v2 = vdupq_n_f64(0.0);
    float64x2_t v3 = vdupq_n_f64(0.0);
    size_t k = 0;
    for (; k + 8 <= dim; k += 8) {
        const float64x2_t d0 = vsubq_f64(vld1q_f64(pi + k + 0), vld1q_f64(pj + k + 0));
        const float64x2_t d1 = vsubq_f64(vld1q_f64(pi + k + 2), vld1q_f64(pj + k + 2));
        const float64x2_t d2 = vsubq_f64(vld1q_f64(pi + k + 4), vld1q_f64(pj + k + 4));
        const float64x2_t d3 = vsubq_f64(vld1q_f64(pi + k + 6), vld1q_f64(pj + k + 6));
        v0 = vfmaq_f64(v0, d0, d0);
        v1 = vfmaq_f64(v1, d1, d1);
        v2 = vfmaq_f64(v2, d2, d2);
        v3 = vfmaq_f64(v3, d3, d3);
    }
    t_float a0 = vgetq_lane_f64(v0, 0);
    for (; k < dim; ++k) {
        const t_float diff = pi[k] - pj[k];
        a0 = __builtin_fma(diff, diff, a0);
    }
    return ((a0 + vgetq_lane_f64(v0, 1)) + (vgetq_lane_f64(v1, 0) + vgetq_lane_f64(v1, 1)))
        + ((vgetq_lane_f64(v2, 0) + vgetq_lane_f64(v2, 1)) + (vgetq_lane_f64(v3, 0) + vgetq_lane_f64(v3, 1)));
#else
    t_float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    t_float a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    size_t k = 0;
    for (; k + 8 <= dim; k += 8) {
        const t_float d0 = pi[k + 0] - pj[k + 0];
        const t_float d1 = pi[k + 1] - pj[k + 1];
        const t_float d2 = pi[k + 2] - pj[k + 2];
        const t_float d3 = pi[k + 3] - pj[k + 3];
        const t_float d4 = pi[k + 4] - pj[k + 4];
        const t_float d5 = pi[k + 5] - pj[k + 5];
        const t_float d6 = pi[k + 6] - pj[k + 6];
        const t_float d7 = pi[k + 7] - pj[k + 7];
        a0 += d0 * d0;
        a1 += d1 * d1;
        a2 += d2 * d2;
        a3 += d3 * d3;
        a4 += d4 * d4;
        a5 += d5 * d5;
        a6 += d6 * d6;
        a7 += d7 * d7;
    }
    for (; k < dim; ++k) {
        const t_float diff = pi[k] - pj[k];
        a0 += diff * diff;
    }
    return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
#endif
}

// Bit-identical 2-target distance sharing `pi` loads across two scan candidates `pjA`, `pjB`.
inline void squaredDistance2(
    const t_float *pi, const t_float *pjA, const t_float *pjB, const t_index dimension,
    t_float &outA, t_float &outB) noexcept {
    const size_t dim = static_cast<size_t>(dimension);
#if defined(__aarch64__)
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0), a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
    float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0), b2 = vdupq_n_f64(0.0), b3 = vdupq_n_f64(0.0);
    size_t k = 0;
    for (; k + 8 <= dim; k += 8) {
        const float64x2_t q0 = vld1q_f64(pi + k + 0);
        const float64x2_t q1 = vld1q_f64(pi + k + 2);
        const float64x2_t q2 = vld1q_f64(pi + k + 4);
        const float64x2_t q3 = vld1q_f64(pi + k + 6);
        const float64x2_t da0 = vsubq_f64(q0, vld1q_f64(pjA + k + 0));
        const float64x2_t da1 = vsubq_f64(q1, vld1q_f64(pjA + k + 2));
        const float64x2_t da2 = vsubq_f64(q2, vld1q_f64(pjA + k + 4));
        const float64x2_t da3 = vsubq_f64(q3, vld1q_f64(pjA + k + 6));
        a0 = vfmaq_f64(a0, da0, da0);
        a1 = vfmaq_f64(a1, da1, da1);
        a2 = vfmaq_f64(a2, da2, da2);
        a3 = vfmaq_f64(a3, da3, da3);
        const float64x2_t db0 = vsubq_f64(q0, vld1q_f64(pjB + k + 0));
        const float64x2_t db1 = vsubq_f64(q1, vld1q_f64(pjB + k + 2));
        const float64x2_t db2 = vsubq_f64(q2, vld1q_f64(pjB + k + 4));
        const float64x2_t db3 = vsubq_f64(q3, vld1q_f64(pjB + k + 6));
        b0 = vfmaq_f64(b0, db0, db0);
        b1 = vfmaq_f64(b1, db1, db1);
        b2 = vfmaq_f64(b2, db2, db2);
        b3 = vfmaq_f64(b3, db3, db3);
    }
    t_float sa0 = vgetq_lane_f64(a0, 0), sb0 = vgetq_lane_f64(b0, 0);
    for (; k < dim; ++k) {
        const t_float da = pi[k] - pjA[k];
        sa0 = __builtin_fma(da, da, sa0);
        const t_float db = pi[k] - pjB[k];
        sb0 = __builtin_fma(db, db, sb0);
    }
    outA = ((sa0 + vgetq_lane_f64(a0, 1)) + (vgetq_lane_f64(a1, 0) + vgetq_lane_f64(a1, 1)))
        + ((vgetq_lane_f64(a2, 0) + vgetq_lane_f64(a2, 1)) + (vgetq_lane_f64(a3, 0) + vgetq_lane_f64(a3, 1)));
    outB = ((sb0 + vgetq_lane_f64(b0, 1)) + (vgetq_lane_f64(b1, 0) + vgetq_lane_f64(b1, 1)))
        + ((vgetq_lane_f64(b2, 0) + vgetq_lane_f64(b2, 1)) + (vgetq_lane_f64(b3, 0) + vgetq_lane_f64(b3, 1)));
#else
    outA = squaredDistance(pi, pjA, dimension);
    outB = squaredDistance(pi, pjB, dimension);
#endif
}

// Bit-identical 4-target distance sharing `pj` loads across 4 base rows `p0..p3`
// for the initial nearest-neighbour triangle pass (`(p0 - pj)^2 .. (p3 - pj)^2`).
inline void squaredDistance4Targets(
    const t_float *pj, const t_float *p0, const t_float *p1, const t_float *p2, const t_float *p3,
    const t_index dimension, t_float &o0, t_float &o1, t_float &o2, t_float &o3) noexcept {
    const size_t dim = static_cast<size_t>(dimension);
#if defined(__aarch64__)
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0), a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
    float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0), b2 = vdupq_n_f64(0.0), b3 = vdupq_n_f64(0.0);
    float64x2_t c0 = vdupq_n_f64(0.0), c1 = vdupq_n_f64(0.0), c2 = vdupq_n_f64(0.0), c3 = vdupq_n_f64(0.0);
    float64x2_t e0 = vdupq_n_f64(0.0), e1 = vdupq_n_f64(0.0), e2 = vdupq_n_f64(0.0), e3 = vdupq_n_f64(0.0);
    size_t k = 0;
    for (; k + 8 <= dim; k += 8) {
        const float64x2_t q0 = vld1q_f64(pj + k + 0);
        const float64x2_t q1 = vld1q_f64(pj + k + 2);
        const float64x2_t q2 = vld1q_f64(pj + k + 4);
        const float64x2_t q3 = vld1q_f64(pj + k + 6);
        float64x2_t d;
        d = vsubq_f64(vld1q_f64(p0 + k + 0), q0); a0 = vfmaq_f64(a0, d, d);
        d = vsubq_f64(vld1q_f64(p0 + k + 2), q1); a1 = vfmaq_f64(a1, d, d);
        d = vsubq_f64(vld1q_f64(p0 + k + 4), q2); a2 = vfmaq_f64(a2, d, d);
        d = vsubq_f64(vld1q_f64(p0 + k + 6), q3); a3 = vfmaq_f64(a3, d, d);

        d = vsubq_f64(vld1q_f64(p1 + k + 0), q0); b0 = vfmaq_f64(b0, d, d);
        d = vsubq_f64(vld1q_f64(p1 + k + 2), q1); b1 = vfmaq_f64(b1, d, d);
        d = vsubq_f64(vld1q_f64(p1 + k + 4), q2); b2 = vfmaq_f64(b2, d, d);
        d = vsubq_f64(vld1q_f64(p1 + k + 6), q3); b3 = vfmaq_f64(b3, d, d);

        d = vsubq_f64(vld1q_f64(p2 + k + 0), q0); c0 = vfmaq_f64(c0, d, d);
        d = vsubq_f64(vld1q_f64(p2 + k + 2), q1); c1 = vfmaq_f64(c1, d, d);
        d = vsubq_f64(vld1q_f64(p2 + k + 4), q2); c2 = vfmaq_f64(c2, d, d);
        d = vsubq_f64(vld1q_f64(p2 + k + 6), q3); c3 = vfmaq_f64(c3, d, d);

        d = vsubq_f64(vld1q_f64(p3 + k + 0), q0); e0 = vfmaq_f64(e0, d, d);
        d = vsubq_f64(vld1q_f64(p3 + k + 2), q1); e1 = vfmaq_f64(e1, d, d);
        d = vsubq_f64(vld1q_f64(p3 + k + 4), q2); e2 = vfmaq_f64(e2, d, d);
        d = vsubq_f64(vld1q_f64(p3 + k + 6), q3); e3 = vfmaq_f64(e3, d, d);
    }
    t_float sa0 = vgetq_lane_f64(a0, 0), sb0 = vgetq_lane_f64(b0, 0);
    t_float sc0 = vgetq_lane_f64(c0, 0), se0 = vgetq_lane_f64(e0, 0);
    for (; k < dim; ++k) {
        const t_float q = pj[k];
        const t_float da = p0[k] - q;
        sa0 = __builtin_fma(da, da, sa0);
        const t_float db = p1[k] - q;
        sb0 = __builtin_fma(db, db, sb0);
        const t_float dc = p2[k] - q;
        sc0 = __builtin_fma(dc, dc, sc0);
        const t_float de = p3[k] - q;
        se0 = __builtin_fma(de, de, se0);
    }
    o0 = ((sa0 + vgetq_lane_f64(a0, 1)) + (vgetq_lane_f64(a1, 0) + vgetq_lane_f64(a1, 1)))
        + ((vgetq_lane_f64(a2, 0) + vgetq_lane_f64(a2, 1)) + (vgetq_lane_f64(a3, 0) + vgetq_lane_f64(a3, 1)));
    o1 = ((sb0 + vgetq_lane_f64(b0, 1)) + (vgetq_lane_f64(b1, 0) + vgetq_lane_f64(b1, 1)))
        + ((vgetq_lane_f64(b2, 0) + vgetq_lane_f64(b2, 1)) + (vgetq_lane_f64(b3, 0) + vgetq_lane_f64(b3, 1)));
    o2 = ((sc0 + vgetq_lane_f64(c0, 1)) + (vgetq_lane_f64(c1, 0) + vgetq_lane_f64(c1, 1)))
        + ((vgetq_lane_f64(c2, 0) + vgetq_lane_f64(c2, 1)) + (vgetq_lane_f64(c3, 0) + vgetq_lane_f64(c3, 1)));
    o3 = ((se0 + vgetq_lane_f64(e0, 1)) + (vgetq_lane_f64(e1, 0) + vgetq_lane_f64(e1, 1)))
        + ((vgetq_lane_f64(e2, 0) + vgetq_lane_f64(e2, 1)) + (vgetq_lane_f64(e3, 0) + vgetq_lane_f64(e3, 1)));
#else
    o0 = squaredDistance(p0, pj, dimension);
    o1 = squaredDistance(p1, pj, dimension);
    o2 = squaredDistance(p2, pj, dimension);
    o3 = squaredDistance(p3, pj, dimension);
#endif
}

// Serial scalar reference distance matching the upstream 8-lane loop. Uses explicit
// `__builtin_fma` on ARM64 so Debug (`-O0`) and `-ffp-contract=off` builds match base `-Os`.
inline t_float squaredDistanceReference(const t_float *pi, const t_float *pj, const t_index dimension) noexcept {
    const size_t dim = static_cast<size_t>(dimension);
    t_float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    t_float a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    size_t k = 0;
    for (; k + 8 <= dim; k += 8) {
        const t_float d0 = pi[k + 0] - pj[k + 0];
        const t_float d1 = pi[k + 1] - pj[k + 1];
        const t_float d2 = pi[k + 2] - pj[k + 2];
        const t_float d3 = pi[k + 3] - pj[k + 3];
        const t_float d4 = pi[k + 4] - pj[k + 4];
        const t_float d5 = pi[k + 5] - pj[k + 5];
        const t_float d6 = pi[k + 6] - pj[k + 6];
        const t_float d7 = pi[k + 7] - pj[k + 7];
#if defined(__aarch64__)
        a0 = __builtin_fma(d0, d0, a0);
        a1 = __builtin_fma(d1, d1, a1);
        a2 = __builtin_fma(d2, d2, a2);
        a3 = __builtin_fma(d3, d3, a3);
        a4 = __builtin_fma(d4, d4, a4);
        a5 = __builtin_fma(d5, d5, a5);
        a6 = __builtin_fma(d6, d6, a6);
        a7 = __builtin_fma(d7, d7, a7);
#else
        a0 += d0 * d0;
        a1 += d1 * d1;
        a2 += d2 * d2;
        a3 += d3 * d3;
        a4 += d4 * d4;
        a5 += d5 * d5;
        a6 += d6 * d6;
        a7 += d7 * d7;
#endif
    }
    for (; k < dim; ++k) {
        const t_float diff = pi[k] - pj[k];
#if defined(__aarch64__)
        a0 = __builtin_fma(diff, diff, a0);
#else
        a0 += diff * diff;
#endif
    }
    return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

template <bool UseReference = false>
struct CentroidDissimilarity {
    const t_float *data;
    const t_index dimension;
    const t_index count;
    std::vector<t_float> centroidStorage;
    std::vector<t_index> members;

    CentroidDissimilarity(const t_float *input, t_index sampleCount, t_index dim,
                          const int32_t *weights = nullptr)
        : data(input),
          dimension(dim),
          count(sampleCount),
          centroidStorage(
              sampleCount > 1 ? static_cast<size_t>(sampleCount - 1) * static_cast<size_t>(dim) : 0u),
          members(sampleCount > 0 ? static_cast<size_t>(sampleCount) * 2u - 1u : 0u, 0) {
        for (t_index i = 0; i < count; ++i) {
            members[static_cast<size_t>(i)] = weights ? static_cast<t_index>(weights[i]) : 1;
        }
    }

    template <bool checkNaN>
    t_float sqeuclidean(const t_index i, const t_index j) const {
        const t_float *pi = basePointer(i);
        const t_float *pj = basePointer(j);
        t_float sum = UseReference ? squaredDistanceReference(pi, pj, dimension) : squaredDistance(pi, pj, dimension);
        if constexpr (checkNaN) {
#if HAVE_DIAGNOSTIC
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
#endif
            if (fc_isnan(sum)) {
#if HAVE_DIAGNOSTIC
#pragma GCC diagnostic pop
#endif
                throw nan_error();
            }
        }
        return sum;
    }

    t_float sqeuclidean_extended(const t_index i, const t_index j) const {
        const t_float *pi = extendedPointer(i);
        const t_float *pj = extendedPointer(j);
        t_float sum = UseReference ? squaredDistanceReference(pi, pj, dimension) : squaredDistance(pi, pj, dimension);
#if HAVE_DIAGNOSTIC
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
#endif
        if (fc_isnan(sum)) {
            throw nan_error();
        }
#if HAVE_DIAGNOSTIC
#pragma GCC diagnostic pop
#endif
        return sum;
    }

    // Same value as sqeuclidean_extended, without the NaN throw: the parallel
    // scans must not throw inside a dispatch block, so they flag NaN and throw
    // after the scan.
    t_float sqeuclidean_extended_nothrow(const t_index i, const t_index j) const noexcept {
        return squaredDistance(extendedPointer(i), extendedPointer(j), dimension);
    }

    void sqeuclidean_extended_nothrow_pair(
        const t_index fixedNode, const t_index jA, const t_index jB,
        t_float &dA, t_float &dB) const noexcept {
        squaredDistance2(extendedPointer(fixedNode), extendedPointer(jA), extendedPointer(jB), dimension, dA, dB);
    }

    void sqeuclidean_base_4(
        const t_index j, const t_index i0,
        t_float &d0, t_float &d1, t_float &d2, t_float &d3) const noexcept {
        squaredDistance4Targets(
            basePointer(j), basePointer(i0), basePointer(i0 + 1), basePointer(i0 + 2),
            basePointer(i0 + 3), dimension, d0, d1, d2, d3);
    }

    void merge(const t_index i, const t_index j, const t_index newNode) {
        const t_float *pi = extendedPointer(i);
        const t_float *pj = extendedPointer(j);
        t_float *pn = centroidPointer(newNode);
        const t_float mi = static_cast<t_float>(members[static_cast<size_t>(i)]);
        const t_float mj = static_cast<t_float>(members[static_cast<size_t>(j)]);
        const t_float denom = mi + mj;
        for (t_index k = 0; k < dimension; ++k) {
#if defined(__aarch64__)
            pn[k] = __builtin_fma(pi[k], mi, pj[k] * mj) / denom;
#else
            pn[k] = (pi[k] * mi + pj[k] * mj) / denom;
#endif
        }
        members[static_cast<size_t>(newNode)] = members[static_cast<size_t>(i)] + members[static_cast<size_t>(j)];
    }

    void merge_weighted(const t_index i, const t_index j, const t_index newNode) {
        const t_float *pi = extendedPointer(i);
        const t_float *pj = extendedPointer(j);
        t_float *pn = centroidPointer(newNode);
        for (t_index k = 0; k < dimension; ++k) {
            pn[k] = static_cast<t_float>(0.5) * (pi[k] + pj[k]);
        }
        members[static_cast<size_t>(newNode)] = members[static_cast<size_t>(i)] + members[static_cast<size_t>(j)];
    }

    t_float ward(const t_index i, const t_index j) const {
        return sqeuclidean<true>(i, j);
    }

    t_float ward_initial(const t_index i, const t_index j) const {
        return sqeuclidean<true>(i, j);
    }

    static t_float ward_initial_conversion(const t_float value) {
        return value * static_cast<t_float>(0.5);
    }

    t_float ward_extended(const t_index i, const t_index j) const {
        return sqeuclidean_extended(i, j);
    }

    void postprocess(cluster_result &result) const {
        result.sqrt();
    }

private:
    const t_float *basePointer(const t_index index) const noexcept {
        return data + static_cast<size_t>(index) * static_cast<size_t>(dimension);
    }

    const t_float *extendedPointer(const t_index index) const noexcept {
        if (index < count) {
            return basePointer(index);
        }
        return centroidStorage.data() + static_cast<size_t>(index - count) * static_cast<size_t>(dimension);
    }

    t_float *centroidPointer(const t_index index) noexcept {
        return centroidStorage.data() + static_cast<size_t>(index - count) * static_cast<size_t>(dimension);
    }
};

class LinkageOutput {
public:
    explicit LinkageOutput(t_float *buffer) : cursor(buffer) {}

    void append(t_index node1, t_index node2, t_float distance, t_float size) {
        if (node1 < node2) {
            *(cursor++) = static_cast<t_float>(node1);
            *(cursor++) = static_cast<t_float>(node2);
        } else {
            *(cursor++) = static_cast<t_float>(node2);
            *(cursor++) = static_cast<t_float>(node1);
        }
        *(cursor++) = distance;
        *(cursor++) = size;
    }

private:
    t_float *cursor;
};

template <bool sorted>
void generateSciPyDendrogram(t_float *Z, cluster_result &Z2, const t_index N) {
    union_find nodes(sorted ? 0 : N);
    if (!sorted) {
        std::stable_sort(Z2[0], Z2[N - 1]);
    }

    LinkageOutput output(Z);
    t_index node1;
    t_index node2;

    for (node const *entry = Z2[0]; entry != Z2[N - 1]; ++entry) {
        if (sorted) {
            node1 = entry->node1;
            node2 = entry->node2;
        } else {
            node1 = nodes.Find(entry->node1);
            node2 = nodes.Find(entry->node2);
            nodes.Union(node1, node2);
        }
        output.append(node1, node2, entry->dist,
                      ((node1 < N) ? 1 : Z_(node1 - N, 3)) + ((node2 < N) ? 1 : Z_(node2 - N, 3)));
    }
}

} // namespace

#include "CentroidLinkageParallel.hpp"

namespace {

template <bool UseReference>
fastcluster_wrapper_status computeCentroidLinkageImpl(
    const double *data,
    size_t pointCount,
    size_t dimension,
    const int32_t *weights,
    double *dendrogramOut,
    size_t dendrogramLength
) {
    if (data == nullptr || dendrogramOut == nullptr) {
        return FASTCLUSTER_WRAPPER_INVALID_ARGUMENT;
    }
    if (pointCount == 0) {
        return FASTCLUSTER_WRAPPER_SUCCESS;
    }
    if (dimension == 0) {
        return FASTCLUSTER_WRAPPER_INVALID_ARGUMENT;
    }
    if (pointCount > static_cast<size_t>(MAX_INDEX / 4) || dimension > static_cast<size_t>(MAX_INDEX)) {
        return FASTCLUSTER_WRAPPER_INDEX_OVERFLOW;
    }
    if (pointCount > (std::numeric_limits<size_t>::max() / sizeof(t_float)) / dimension
        || pointCount > std::numeric_limits<size_t>::max() / 4u)
    {
        return FASTCLUSTER_WRAPPER_INDEX_OVERFLOW;
    }

    const size_t requiredLength = (pointCount > 1) ? (pointCount - 1) * 4 : 0;
    if (dendrogramLength < requiredLength) {
        return FASTCLUSTER_WRAPPER_OUTPUT_TOO_SMALL;
    }

    if (pointCount == 1) {
        if (weights != nullptr && weights[0] < 1) {
            return FASTCLUSTER_WRAPPER_INVALID_ARGUMENT;
        }
        return FASTCLUSTER_WRAPPER_SUCCESS;
    }

    try {
        const t_index N = static_cast<t_index>(pointCount);
        const t_index dim = static_cast<t_index>(dimension);

        if (weights != nullptr) {
            // Member counts sum into t_index; keep the total in range too.
            int64_t total = 0;
            for (size_t i = 0; i < pointCount; ++i) {
                if (weights[i] < 1) {
                    return FASTCLUSTER_WRAPPER_INVALID_ARGUMENT;
                }
                total += weights[i];
            }
            if (total > static_cast<int64_t>(MAX_INDEX)) {
                return FASTCLUSTER_WRAPPER_INDEX_OVERFLOW;
            }
        }
        CentroidDissimilarity<UseReference> dist(data, N, dim, weights);
        cluster_result result(N - 1);
        if constexpr (UseReference) {
            generic_linkage_vector_alternative<METHOD_VECTOR_CENTROID>(N, dist, result);
        } else {
            centroidLinkageParallel(N, dist, result);
        }
        dist.postprocess(result);
        generateSciPyDendrogram<true>(dendrogramOut, result, N);
        if (weights != nullptr) {
            // generateSciPyDendrogram counts every leaf as one observation;
            // column 3 must count a weighted leaf as `weights[leaf]`.
            for (t_index row = 0; row < N - 1; ++row) {
                double *entry = dendrogramOut + static_cast<size_t>(row) * 4;
                double size = 0;
                for (int child = 0; child < 2; ++child) {
                    const double rawNode = entry[child];
                    if (!std::isfinite(rawNode) || rawNode < 0.0 || rawNode >= static_cast<double>(N + row)) {
                        return FASTCLUSTER_WRAPPER_RUNTIME_ERROR;
                    }
                    const t_index node = static_cast<t_index>(rawNode);
                    if (node < 0 || (node >= N && (node - N) >= row)) {
                        return FASTCLUSTER_WRAPPER_RUNTIME_ERROR;
                    }
                    size += node < N ? static_cast<double>(weights[node])
                                     : dendrogramOut[static_cast<size_t>(node - N) * 4 + 3];
                }
                entry[3] = size;
            }
        }
        return FASTCLUSTER_WRAPPER_SUCCESS;
    } catch (const std::bad_alloc &) {
        return FASTCLUSTER_WRAPPER_ALLOCATION_FAILURE;
    } catch (const nan_error &) {
        return FASTCLUSTER_WRAPPER_RUNTIME_ERROR;
    } catch (const std::exception &) {
        return FASTCLUSTER_WRAPPER_RUNTIME_ERROR;
    } catch (...) {
        return FASTCLUSTER_WRAPPER_UNKNOWN_ERROR;
    }
}

} // namespace

fastcluster_wrapper_status fastcluster_compute_centroid_linkage(
    const double *data,
    size_t pointCount,
    size_t dimension,
    double *dendrogramOut,
    size_t dendrogramLength
) {
    return fastcluster_compute_centroid_linkage_weighted(
        data, pointCount, dimension, nullptr, dendrogramOut, dendrogramLength);
}

fastcluster_wrapper_status fastcluster_compute_centroid_linkage_weighted(
    const double *data,
    size_t pointCount,
    size_t dimension,
    const int32_t *weights,
    double *dendrogramOut,
    size_t dendrogramLength
) {
    return computeCentroidLinkageImpl<false>(
        data, pointCount, dimension, weights, dendrogramOut, dendrogramLength);
}

fastcluster_wrapper_status fastcluster_compute_centroid_linkage_reference(
    const double *data,
    size_t pointCount,
    size_t dimension,
    const int32_t *weights,
    double *dendrogramOut,
    size_t dendrogramLength
) {
    return computeCentroidLinkageImpl<true>(
        data, pointCount, dimension, weights, dendrogramOut, dendrogramLength);
}

fastcluster_wrapper_status fastcluster_compute_average_linkage_from_distances(
    double *condensedDistances,
    size_t pointCount,
    double *dendrogramOut,
    size_t dendrogramLength
) {
    if (condensedDistances == nullptr || dendrogramOut == nullptr) {
        return FASTCLUSTER_WRAPPER_INVALID_ARGUMENT;
    }
    if (pointCount == 0) {
        return FASTCLUSTER_WRAPPER_SUCCESS;
    }
    if (pointCount > static_cast<size_t>(MAX_INDEX / 4)
        || pointCount > std::numeric_limits<size_t>::max() / 4u)
    {
        return FASTCLUSTER_WRAPPER_INDEX_OVERFLOW;
    }

    const size_t requiredLength = (pointCount > 1) ? (pointCount - 1) * 4 : 0;
    if (dendrogramLength < requiredLength) {
        return FASTCLUSTER_WRAPPER_OUTPUT_TOO_SMALL;
    }

    if (pointCount == 1) {
        return FASTCLUSTER_WRAPPER_SUCCESS;
    }

    try {
        const t_index N = static_cast<t_index>(pointCount);
        std::vector<t_index> members(static_cast<size_t>(N), 1);
        cluster_result result(N - 1);
        NN_chain_core<METHOD_METR_AVERAGE, t_index>(
            N, condensedDistances, members.data(), result);
        // NN_chain_core does NOT sort the dendrogram entries — pass
        // sorted=false so generateSciPyDendrogram sorts them first
        // (same behavior as scipy.cluster.hierarchy.linkage).
        generateSciPyDendrogram<false>(dendrogramOut, result, N);
        return FASTCLUSTER_WRAPPER_SUCCESS;
    } catch (const std::bad_alloc &) {
        return FASTCLUSTER_WRAPPER_ALLOCATION_FAILURE;
    } catch (const nan_error &) {
        return FASTCLUSTER_WRAPPER_RUNTIME_ERROR;
    } catch (const std::exception &) {
        return FASTCLUSTER_WRAPPER_RUNTIME_ERROR;
    } catch (...) {
        return FASTCLUSTER_WRAPPER_UNKNOWN_ERROR;
    }
}
