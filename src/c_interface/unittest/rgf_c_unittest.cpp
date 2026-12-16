#include <gtest/gtest.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <complex>
#include <cstring>
#include <math.h>
#include <lapacke.h>
#include "libnegf_c_interface.h"
#include "float.h"



// -------------------------------------------------------------------
// gcc src/c_interface/unittest/rgf_c_unittest.cpp -o rgf_c_test  -L ./LibNEGFCInterfaceBundle/lib -lNEGF_C -Wl,-rpath,'$ORIGIN/LibNEGFCInterfaceBundle/lib' -llapacke -lm
// -------------------------------------------------------------------

// Helper function to generate a random double between 0.0 and 1.0
double rand_double() {
    return (double)rand() / (double)RAND_MAX;
}

// Takes a column-major n x m complex matrix `dense` and inverts it using lapacke, returning a pointer to the inverted matrix.
double _Complex* invert_dense_column_major(int32_t n, int32_t m, double _Complex* dense) {
    lapack_int lda = m; // Leading dimension for column-major storage
    lapack_int* ipiv = (lapack_int*)malloc(n * sizeof(lapack_int)); // Pivot indices for LAPACK    
    double _Complex* dense_copy = (double _Complex*)malloc((size_t)n * m * sizeof(double _Complex));
    if (!dense_copy || !ipiv) {
        printf("Memory allocation failed for dense_copy or ipiv!\n");
        free(dense_copy);
        free(ipiv);
        return NULL;
    }
    memcpy(dense_copy, dense, n * m * sizeof(double _Complex));
    // Perform LU factorization
    int info = LAPACKE_zgetrf(LAPACK_COL_MAJOR, n, m, dense_copy, lda, ipiv);
    if(info != 0) {
        printf("LU factorization failed with info = %d\n", info);
        free(dense_copy);
        free(ipiv);
        return NULL;
    }
    // Compute the inverse using the LU factorization
   info = LAPACKE_zgetri(LAPACK_COL_MAJOR, n, dense_copy, lda, ipiv);
    if(info != 0) {
        printf("Matrix inversion failed with info = %d\n", info);
        free(dense_copy);
        free(ipiv);
        return NULL;
    }
    free(ipiv);
    return dense_copy;
}


TEST(CInterface, RGF) {
    const char* algo = "DDRGF"; //Possible values: "RGF", "DDRGF", "KELDYSH"
    // Seed the random number generator
    srand(1234); // Fixed seed for reproducibility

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
    double _Complex* nzval_in = (double _Complex*)malloc(nnz * sizeof(double _Complex));

    if (!colptr_in || !rowval_in || !nzval_in) {
        printf("Memory allocation failed!\n");
        FAIL() << "Memory allocation failed for CSC arrays.";        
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
                nzval_in[nz_count] = rand_double() + rand_double() * _Complex_I;
                if (K != block_col) {
                    // For off-diagonal blocks, make the values smaller to simulate weaker coupling
                    nzval_in[nz_count] *= 0.3;
                }               
                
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
    double _Complex* dense = (double _Complex*)calloc((size_t)m * (size_t)n, sizeof(double _Complex));
    if (!dense) {
        printf("Dense matrix memory allocation failed!\n");
        free(colptr_in);
        free(rowval_in);
        free(nzval_in);
        free(block_sizes_in);
        FAIL() << "Memory allocation failed for dense matrix.";        
    }

    for (int32_t j = 0; j < n; j++) {
        for (int32_t idx = colptr_in[j]; idx < colptr_in[j + 1]; idx++) {
            int32_t i = rowval_in[idx];
            
            // Row-major indexing (standard C: dense[row][col])
            //dense[(size_t)i * (size_t)n + (size_t)j] = nzval_in[idx];
            
            // NOTE: If passing to Julia/LAPACK/BLAS, use column-major instead:
            dense[(size_t)j * (size_t)m + (size_t)i] = nzval_in[idx];        
            }
    }


    // 8. Compute the inverse of dense
    double _Complex* inv_dense = invert_dense_column_major(n, m, dense);
    if (inv_dense) {
    // Access entry (row i, col j) via: inv_dense[(size_t)i * m + j]
    printf("inv[0][0] = %.6f %+.6fi\n",
           creal(inv_dense[0 * m + 0]), cimag(inv_dense[0 * m + 0]));       
    }    

    printf("\n--- Calling Julia Library ---\n\n");

    // 9. Call the Julia function
    CCscMatrix result = run_bndiag_wrapper(
        algo, m, n, nnz, colptr_in, rowval_in, nzval_in,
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


    // 10. Compute relative error between the inverted dense matrix and the result from Julia
    double rel_err = 0.0;

    ASSERT_NE(inv_dense, nullptr) << "Matrix inversion failed, inv_dense is NULL.";
    if (inv_dense) {
        double diff_sq_sum = 0.0;
        double ref_sq_sum  = 0.0;

        for (int32_t j = 0; j < n; j++) {
            for (int32_t idx = result.colptr[j]; idx < result.colptr[j + 1]; idx++) {
                int32_t i = result.rowval[idx];

                double _Complex exact_val = inv_dense[(size_t)j * (size_t)m + (size_t)i]; // Column-major indexing
                //double _Complex exact_val = inv_dense[(size_t)i * (size_t)n + (size_t)j]; // Row-major indexing
                double _Complex negf_val  = result.nzval[idx];

                double diff_abs = cabs(negf_val - exact_val);
                double ref_abs  = cabs(exact_val);

                diff_sq_sum += diff_abs * diff_abs;
                ref_sq_sum  += ref_abs * ref_abs;
            }
        }

        rel_err = sqrt(diff_sq_sum) / sqrt(ref_sq_sum);

        EXPECT_LT(rel_err, DBL_EPSILON * 1.0E4)  << "Relative error is too large:" << rel_err; // Using Google Test to assert the condition
        
        //if(rel_err < DBL_EPSILON * 1.0E4){
        //    printf("Test passed\n");
        //}        
    }

        printf("rel error on block-tridiagonal: %.3e\n", rel_err);


    // 11. CRITICAL: Cleanup Memory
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
}