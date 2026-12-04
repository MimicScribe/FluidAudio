#ifndef FASTCLUSTER_WRAPPER_H
#define FASTCLUSTER_WRAPPER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Error codes returned by fastcluster wrapper.
typedef enum {
    FASTCLUSTER_WRAPPER_SUCCESS = 0,
    FASTCLUSTER_WRAPPER_INVALID_ARGUMENT = 1,
    FASTCLUSTER_WRAPPER_INDEX_OVERFLOW = 2,
    FASTCLUSTER_WRAPPER_OUTPUT_TOO_SMALL = 3,
    FASTCLUSTER_WRAPPER_ALLOCATION_FAILURE = 4,
    FASTCLUSTER_WRAPPER_RUNTIME_ERROR = 5,
    FASTCLUSTER_WRAPPER_UNKNOWN_ERROR = 255
} fastcluster_wrapper_status;

/// Compute centroid linkage dendrogram for the provided feature matrix.
///
/// - Parameters:
///   - data: Pointer to `pointCount * dimension` doubles laid out row-major.
///   - pointCount: Number of vectors (>= 1).
///   - dimension: Feature dimension (> 0).
///   - dendrogramOut: Output buffer receiving `(pointCount - 1) * 4` doubles in SciPy
///     linkage format (columns: left, right, distance, sample_count).
///   - dendrogramLength: Length of `dendrogramOut` in elements.
///
/// - Returns:
///   - `FASTCLUSTER_WRAPPER_SUCCESS` on success.
///   - One of the error codes above otherwise.
fastcluster_wrapper_status fastcluster_compute_centroid_linkage(
    const double *data,
    size_t pointCount,
    size_t dimension,
    double *dendrogramOut,
    size_t dendrogramLength
);

/// Centroid linkage over WEIGHTED points: point `i` stands for `weights[i]`
/// identical observations (MimicScribe fork). Weights only seed each leaf's
/// member count, which the centroid update `(ci*mi + cj*mj)/(mi+mj)` reads, so
/// collapsing k exact duplicates into one point of weight k reproduces the
/// unweighted clustering above the duplicates' zero-distance merges.
/// `weights == NULL` means all ones (same as the unweighted entry point).
///
/// - Returns: `FASTCLUSTER_WRAPPER_INVALID_ARGUMENT` if any weight is < 1.
fastcluster_wrapper_status fastcluster_compute_centroid_linkage_weighted(
    const double *data,
    size_t pointCount,
    size_t dimension,
    const int32_t *weights,
    double *dendrogramOut,
    size_t dendrogramLength
);

/// Slow single-threaded centroid-linkage reference entry point for tests and
/// equivalence gates. Uses upstream `generic_linkage_vector_alternative` with
/// the 8-lane scalar distance loop and identical argument/weight validation.
fastcluster_wrapper_status fastcluster_compute_centroid_linkage_reference(
    const double *data,
    size_t pointCount,
    size_t dimension,
    const int32_t *weights,
    double *dendrogramOut,
    size_t dendrogramLength
);

/// Compute average-linkage dendrogram from a precomputed condensed
/// distance matrix. Suitable for custom metrics (e.g., PLDA-LLR
/// distance) where the data is not in a Euclidean vector space.
///
/// - Parameters:
///   - condensedDistances: Pointer to `pointCount * (pointCount - 1) / 2`
///     doubles, upper-triangular packed in row-major order:
///     D[i,j] (i < j) is at index `i*(2*N - i - 1)/2 + (j - i - 1)`.
///     Must be symmetric pairwise distances (non-negative; smaller =
///     more similar). The buffer IS MUTATED by NN_chain — caller
///     should treat it as consumed.
///   - pointCount: Number of original points (>= 1).
///   - dendrogramOut: Output buffer receiving `(pointCount - 1) * 4`
///     doubles in SciPy linkage format (left, right, distance, count).
///   - dendrogramLength: Length of `dendrogramOut` in elements.
///
/// - Returns:
///   - `FASTCLUSTER_WRAPPER_SUCCESS` on success.
///   - One of the error codes above otherwise.
fastcluster_wrapper_status fastcluster_compute_average_linkage_from_distances(
    double *condensedDistances,
    size_t pointCount,
    double *dendrogramOut,
    size_t dendrogramLength
);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // FASTCLUSTER_WRAPPER_H
