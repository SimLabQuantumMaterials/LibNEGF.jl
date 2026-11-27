#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <complex.h>
#include <assert.h>
#include "libnegf_c_interface.h"

// -------------------------------------------------------------------
// gcc rgf_c_unittest.c -o rgf_c_test  -L./LibNEGFCInterfaceBundle/lib -lNEGF_C -Wl,-rpath,'$ORIGIN/LibNEGFCInterfaceBundle/lib' -lm
// -------------------------------------------------------------------

int main() {
    printf("\nLibNEGF.jl C wrapper unit test\n\n");

    printf("--- Generating Minimal Block-Tridiagonal Complex CSC Matrix ---\n");

    // 1. Matrix parameters (3 blocks of size 2 -> 6x6 matrix)
    int32_t n_blocks = 3;
    int32_t block_size = 2;
    int32_t m = n_blocks * block_size; // m = 6
    int32_t n = n_blocks * block_size; // n = 6

    // Total blocks = 3*N_blocks - 2 = 7.  
    int32_t total_blocks = 3 * n_blocks - 2;
    int32_t nnz = total_blocks * (block_size * block_size); // nnz = 28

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

    // 3. Populate the CSC arrays with a known 6x6 block-tridiagonal matrix:
    //    [ 4+1i   1    -1     0     0     0   ]
    //    [  1    4+1i   0    -1     0     0   ]
    //    [ -1     0     5     1    -1     0   ]
    //    [  0    -1     1     5     0    -1   ]
    //    [  0     0    -1     0    6-1i   1   ]
    //    [  0     0     0    -1     1    6-1i ]
    memcpy(colptr_in, (int32_t[]){0, 4, 8, 14, 20, 24, 28}, (n + 1) * sizeof(int32_t));

    memcpy(rowval_in, (int32_t[]){
        0, 1, 2, 3,        // Col 0 (Block 0 & Block 1)
        0, 1, 2, 3,        // Col 1
        0, 1, 2, 3, 4, 5,  // Col 2 (Block 0, Block 1 & Block 2)
        0, 1, 2, 3, 4, 5,  // Col 3
        2, 3, 4, 5,        // Col 4 (Block 1 & Block 2)
        2, 3, 4, 5         // Col 5
    }, nnz * sizeof(int32_t));

    memcpy(nzval_in, (double complex[]){
        4.0 + 1.0 * I,  1.0 + 0.0 * I, -1.0 + 0.0 * I,  0.0 + 0.0 * I,                                  // Col 0
        1.0 + 0.0 * I,  4.0 + 1.0 * I,  0.0 + 0.0 * I, -1.0 + 0.0 * I,                                  // Col 1
       -1.0 + 0.0 * I,  0.0 + 0.0 * I,  5.0 + 0.0 * I,  1.0 + 0.0 * I, -1.0 + 0.0 * I,  0.0 + 0.0 * I,  // Col 2
        0.0 + 0.0 * I, -1.0 + 0.0 * I,  1.0 + 0.0 * I,  5.0 + 0.0 * I,  0.0 + 0.0 * I, -1.0 + 0.0 * I,  // Col 3
       -1.0 + 0.0 * I,  0.0 + 0.0 * I,  6.0 - 1.0 * I,  1.0 + 0.0 * I,                                  // Col 4
        0.0 + 0.0 * I, -1.0 + 0.0 * I,  1.0 + 0.0 * I,  6.0 - 1.0 * I                                   // Col 5
    }, nnz * sizeof(double complex));

    // 4. Construct Block Sizes Vector
    int32_t* block_sizes_in = (int32_t*)malloc(n_blocks * sizeof(int32_t));
    if (!block_sizes_in) {
        printf("Memory allocation failed!\n");
        return 1;
    }
    for (int i = 0; i < n_blocks; i++) {
        block_sizes_in[i] = block_size; // Populate [2, 2, 2]
    }

    // 5. Construct the Dictionary inputs
    int32_t n_dict = 2;
    const char* dict_keys_in[] = {"in", "out"};
    int32_t dict_vals_in[] = {3, 3};

    // 6. Boolean
    int32_t is_hermitian = 0;

    printf("\n--- Calling Julia Library ---\n\n");

    // 7. Call the Julia function
    CCscMatrix result = run_bndiag_wrapper(
        m, n, nnz, colptr_in, rowval_in, nzval_in,
        n_blocks, block_sizes_in,
        n_dict, dict_keys_in, dict_vals_in,
        is_hermitian
    );

    printf("\n--- Back in C: Verifying Results ---\n");
    printf("Returned Matrix Size: %d x %d\n", result.m, result.n);
    printf("Returned Non-zeros: %d\n", result.nnz);

    // Check output dimensions and CSC pointer structure
    assert(result.m == m && result.n == n && result.nnz == nnz && "FAIL: Output dimensions/nnz mismatch");
    assert(result.colptr != NULL && result.rowval != NULL && result.nzval != NULL && "FAIL: NULL output pointers");
    assert(result.colptr[0] == 0 && result.colptr[1] == 4 && result.colptr[2] == 8 &&
           result.colptr[3] == 14 && result.colptr[4] == 20 && result.colptr[5] == 24 &&
           result.colptr[6] == 28 && "FAIL: Output colptr mismatch");

    // Exact analytical block-tridiagonal inverse M^-1 (stored column-major: expected[col * 6 + row])    
    double complex expected[36] = {
        // Col 0
         0.2605316091954022 - 0.0792959770114942 * I,
        -0.0619683908045977 + 0.0382040229885057 * I,
         0.0594540229885057 - 0.0184482758620690 * I,
        -0.0255459770114942 + 0.0115517241379310 * I,
         0.0000000000000000 + 0.0000000000000000 * I,
         0.0000000000000000 + 0.0000000000000000 * I,
        // Col 1
        -0.0619683908045977 + 0.0382040229885057 * I,
         0.2605316091954023 - 0.0792959770114943 * I,
        -0.0255459770114943 + 0.0115517241379310 * I,
         0.0594540229885057 - 0.0184482758620690 * I,
         0.0000000000000000 + 0.0000000000000000 * I,
         0.0000000000000000 + 0.0000000000000000 * I,
        // Col 2
         0.0594540229885057 - 0.0184482758620690 * I,
        -0.0255459770114942 + 0.0115517241379310 * I,
         0.2307183908045976 - 0.0027873563218391 * I,
        -0.0542816091954023 + 0.0022126436781609 * I,
         0.0398563218390805 + 0.0067241379310345 * I,
        -0.0151436781609195 - 0.0032758620689655 * I,
        // Col 3
        -0.0255459770114943 + 0.0115517241379310 * I,
         0.0594540229885057 - 0.0184482758620690 * I,
        -0.0542816091954023 + 0.0022126436781609 * I,
         0.2307183908045977 - 0.0027873563218391 * I,
        -0.0151436781609195 - 0.0032758620689655 * I,
         0.0398563218390805 + 0.0067241379310345 * I,
        // Col 4
         0.0000000000000000 + 0.0000000000000000 * I,
         0.0000000000000000 + 0.0000000000000000 * I,
         0.0398563218390804 + 0.0067241379310345 * I,
        -0.0151436781609195 - 0.0032758620689655 * I,
         0.1729454022988506 + 0.0317385057471264 * I,
        -0.0295545977011494 - 0.0107614942528736 * I,
        // Col 5
         0.0000000000000000 + 0.0000000000000000 * I,
         0.0000000000000000 + 0.0000000000000000 * I,
        -0.0151436781609195 - 0.0032758620689655 * I,
         0.0398563218390805 + 0.0067241379310345 * I,
        -0.0295545977011494 - 0.0107614942528736 * I,
         0.1729454022988506 + 0.0317385057471264 * I
    };

    double max_err = 0.0;
    for (int col = 0; col < n; col++) {
        for (int p = result.colptr[col]; p < result.colptr[col + 1]; p++) {
            int row = result.rowval[p];

            // Ensure outer corner blocks (2,0) and (0,2) were excluded
            assert(!(col < 2 && row >= 4) && "FAIL: Unexpected corner block (2,0) returned!");
            assert(!(col >= 4 && row < 2) && "FAIL: Unexpected corner block (0,2) returned!");

            int idx = col * n + row;
            double err = cabs(result.nzval[p] - expected[idx]);
            if (err > max_err) {
                max_err = err;
            }
            if (err > 1e-12) {
                fprintf(stderr, "FAIL at (%d,%d): got %.12f + %.12fi, expected %.12f + %.12fi\n",
                        row, col, creal(result.nzval[p]), cimag(result.nzval[p]),
                        creal(expected[idx]), cimag(expected[idx]));
                return 1;
            }
        }
    }

    printf("Max Error vs Analytical Solution: %.3e\n", max_err);
    printf("PASS: Output matches exact analytical solution!\n");

    // 8. CRITICAL: Cleanup Memory
    // Free the arrays we dynamically allocated for the inputs
    free(colptr_in);
    free(rowval_in);
    free(nzval_in);
    free(block_sizes_in);

    // Free the arrays Julia allocated and passed back to us
    free(result.colptr);
    free(result.rowval);
    free(result.nzval);

    printf("\nMemory freed successfully. Exiting.\n");
    return 0;
}
