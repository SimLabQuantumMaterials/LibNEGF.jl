#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <complex.h>
#include <string.h>
#include "libnegf_c_interface.h"
// -------------------------------------------------------------------
// gcc rgf_c_unittest.c -o ../../rgf_c_test  -L ../../LibNEGFCInterfaceBundle/lib -lNEGF_C -Wl,-rpath,'$ORIGIN/LibNEGFCInterfaceBundle/lib' -lm
// -------------------------------------------------------------------

// Helper function to generate a random double between 0.0 and 1.0
double rand_double() {
    return (double)rand() / (double)RAND_MAX;
}

// Takes a row-major n x n complex matrix `dense` (element (i, j) at i * n + j)
// and returns a newly allocated row-major inverse matrix A^(-1).
// `dense` is not modified. Caller must free() the returned pointer.
double complex* invert_dense_row_major(int32_t n, const double complex* dense) {
    size_t N = (size_t)n;
    double complex* A = (double complex*)malloc(N * N * sizeof(double complex));
    double complex* inv = (double complex*)calloc(N * N, sizeof(double complex));
    if (!A || !inv) {
        free(A);
        free(inv);
        return NULL;
    }

    // 1. Copy input matrix into working buffer A so `dense` stays intact
    memcpy(A, dense, N * N * sizeof(double complex));

    // 2. Initialize `inv` as the Identity matrix (row-major: row * N + col)
    for (size_t i = 0; i < N; i++) {
        inv[i * N + i] = 1.0 + 0.0 * I;
    }

    // 3. Gauss-Jordan elimination with partial pivoting
    for (size_t col = 0; col < N; col++) {
        // Find pivot row with largest magnitude in current column
        size_t pivot_row = col;
        double max_val = cabs(A[col * N + col]);
        for (size_t row = col + 1; row < N; row++) {
            double val = cabs(A[row * N + col]);
            if (val > max_val) {
                max_val = val;
                pivot_row = row;
            }
        }

        if (max_val < 1e-14) {
            printf("Error: Matrix is singular or nearly singular at col %zu\n", col);
            free(A);
            free(inv);
            return NULL;
        }

        // Swap current row with pivot row (contiguous memory in row-major!)
        if (pivot_row != col) {
            for (size_t k = 0; k < N; k++) {
                double complex tmpA = A[col * N + k];
                A[col * N + k] = A[pivot_row * N + k];
                A[pivot_row * N + k] = tmpA;

                double complex tmpInv = inv[col * N + k];
                inv[col * N + k] = inv[pivot_row * N + k];
                inv[pivot_row * N + k] = tmpInv;
            }
        }

        // Scale pivot row so diagonal element A[col, col] becomes 1
        double complex pivot = A[col * N + col];
        for (size_t k = 0; k < N; k++) {
            A[col * N + k] /= pivot;
            inv[col * N + k] /= pivot;
        }

        // Eliminate current column entries in all other rows
        for (size_t row = 0; row < N; row++) {
            if (row != col) {
                double complex factor = A[row * N + col];
                if (factor != 0.0 + 0.0 * I) {
                    for (size_t k = 0; k < N; k++) {
                        A[row * N + k] -= factor * A[col * N + k];
                        inv[row * N + k] -= factor * inv[col * N + k];
                    }
                }
            }
        }
    }

    free(A);
    return inv; // Row-major inverse: entry (i, j) is inv[i * n + j]
}


int main() {
    // Seed the random number generator
    srand(time(NULL));

    printf("\nLibNEGF.jl C wrapper example\n\n");

    printf("--- Generating Block-Tridiagonal Complex CSC Matrix ---\n");

    // 1. Matrix parameters
    int32_t n_blocks = 20;
    int32_t block_size = 64;
    int32_t m = n_blocks * block_size; //1280
    int32_t n = n_blocks * block_size; //1280
    
    // Calculate exact number of non-zeros (nnz)
    // A block tridiagonal matrix has:
    // - 1 main diagonal of blocks (N blocks)
    // - 1 super-diagonal of blocks (N-1 blocks)
    // - 1 sub-diagonal of blocks (N-1 blocks)
    // Total blocks = 3*N - 2. Elements per block = b^2.
    int32_t total_blocks = 3 * n_blocks - 2; // 3 * 20 - 2 = 58
    int32_t nnz = total_blocks * (block_size * block_size); // 58 * (64^2) = 237568

    printf("Matrix Dimensions: %d x %d\n", m, n);
    printf("Total Non-Zero Elements: %d\n", nnz);

    // 2. Allocate memory for CSC arrays
    int32_t* colptr_in = (int32_t*)malloc((n + 1) * sizeof(int32_t));
    int32_t* rowval_in = (int32_t*)malloc(nnz * sizeof(int32_t));
    double complex* nzval_in = (double complex*)malloc(nnz * sizeof(double complex));

    if (!colptr_in || !rowval_in || !nzval_in) {
        printf("Memory allocation failed!\n");
        return 1;
    }

    // 3. Populate the CSC arrays
    int32_t nz_count = 0;
    
    for (int32_t j = 0; j < n; j++) {
        colptr_in[j] = nz_count;
        
        int32_t block_col = j / block_size; // Which block column are we in?

        // Determine which block rows contain data for this block column
        int32_t block_row_start = (block_col > 0) ? block_col - 1 : 0;
        int32_t block_row_end = (block_col < n_blocks - 1) ? block_col + 1 : n_blocks - 1;

        // Iterate through the valid block rows
        for (int32_t K = block_row_start; K <= block_row_end; K++) {
            // Iterate through the actual rows within this block
            for (int32_t r = 0; r < block_size; r++) {
                int32_t i = K * block_size + r; // Actual row index (0-based)
                
                rowval_in[nz_count] = i;
                
                // Assign a random complex value (a + b*I)
                nzval_in[nz_count] = rand_double() + rand_double() * I;
                
                nz_count++;
            }
        }
    }
    colptr_in[n] = nz_count; // Cap off the colptr array

    // 4. Construct Block Sizes Vector
    int32_t* block_sizes_in = (int32_t*)malloc(n_blocks * sizeof(int32_t));
    for (int i = 0; i < n_blocks; i++) {
        block_sizes_in[i] = block_size; // Populate [64, 64, ..., 64]
    }

    // 5. Construct the Dictionary inputs
    int32_t n_dict = 2;
    const char* dict_keys_in[] = {"in", "out"};
    int32_t dict_vals_in[] = {3, 3};

    // 6. Boolean 
    int32_t is_hermitian = 0;

    // 7. Convert CSC to Dense Matrix (1280 x 1280)
    // calloc zero-initializes all 1,638,400 elements to 0.0 + 0.0*I
    double complex* dense = (double complex*)calloc((size_t)m * (size_t)n, sizeof(double complex));
    if (!dense) {
        printf("Dense matrix memory allocation failed!\n");
        free(colptr_in);
        free(rowval_in);
        free(nzval_in);
        free(block_sizes_in);
        return 1;
    }

    for (int32_t j = 0; j < n; j++) {
        for (int32_t idx = colptr_in[j]; idx < colptr_in[j + 1]; idx++) {
            int32_t i = rowval_in[idx];
            
            // Row-major indexing (standard C: dense[row][col])
            dense[(size_t)i * (size_t)n + (size_t)j] = nzval_in[idx];
            
            // NOTE: If passing to Julia/LAPACK/BLAS, use column-major instead:
            //dense[(size_t)j * (size_t)m + (size_t)i] = nzval_in[idx];        
            }
    }


    // 8. Compute the inverse of dense
    double complex* inv_dense = invert_dense_row_major(n, dense);
    if (inv_dense) {
    // Access entry (row i, col j) via: inv_dense[(size_t)i * n + j]
    printf("inv[0][0] = %.6f %+.6fi\n",
           creal(inv_dense[0 * n + 0]), cimag(inv_dense[0 * n + 0]));       
    }    

    printf("\n--- Calling Julia Library ---\n\n");

    // 9. Call the Julia function
    CCscMatrix result = run_bndiag_wrapper(
        m, n, nnz, colptr_in, rowval_in, nzval_in,
        n_blocks, block_sizes_in,
        n_dict, dict_keys_in, dict_vals_in,
        is_hermitian
    );

    printf("\n--- Back in C: Reading Results ---\n");
    printf("Returned Matrix Size: %d x %d\n", result.m, result.n);
    printf("Returned Non-zeros: %d\n", result.nnz);

    // // Print just the first few values to verify
    // if (result.nnz > 0) {
    //     printf("First 3 Complex Values Returned:\n");
    //     for (int i = 0; i < 3 && i < result.nnz; i++) {
    //         printf("  [%d]: %f + %fi\n", i, creal(result.nzval[i]), cimag(result.nzval[i]));
    //     }
    // }
    double max_err = 0.0;

    if(inv_dense){        
        for (int32_t j = 0; j < n; j++) {
            for (int32_t idx = result.colptr[j]; idx < result.colptr[j + 1]; idx++) {
                // NOTE: Subtract 1 if LibNEGF.jl returns 1-based rowval_out/colptr_out!
                int32_t i = result.rowval[idx];

                double complex exact_val = inv_dense[(size_t)i * (size_t)n + (size_t)j];
                double complex negf_val  = result.nzval[idx];

                double err = cabs(exact_val - negf_val);
                if (err > max_err) {
                    max_err = err;
                }
            }
        }
    }

        printf("Max absolute error on block-tridiagonal: %.3e\n", max_err);


    // 9. CRITICAL: Cleanup Memory
    // Free the arrays we dynamically allocated for the inputs
    free(colptr_in);
    free(rowval_in);
    free(nzval_in);
    free(block_sizes_in);

    // Free the arrays Julia allocated and passed back to us
    free(result.colptr);
    free(result.rowval);
    free(result.nzval);

    // Free the dense matrix
    free(dense);
    free(inv_dense);

    printf("\nMemory freed successfully. Exiting.\n");
    return 0;
}