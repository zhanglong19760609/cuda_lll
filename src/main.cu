#include"../include/algLLL.h"

extern DATATYPE* matrix_base;
extern DATATYPE* matrix_orgbase;
extern DATATYPE* matrix_mu;

extern DATATYPE* device_matrix_base;
extern DATATYPE* device_matrix_orgbase;
int main()
{
    //printf("heheheh\n");
    genMatrixBase(1000,1000,"./data/radomMatrix_1000.txt");
    //printf("2222222222222\n");
    genCUDAMatrixBase();
    setDelta(0.99);
    //printf("heheheh");
    auto start = std::chrono::high_resolution_clock::now();
    reducedLLL();
    auto stop = std::chrono::high_resolution_clock::now();  
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count();
    //std::cout << "Elapsed time: " << duration << " ms\n"; 
    FreeCuda();
    showkColOfBases(0);
    printf("Elapsed time: %ld ms\n",duration );
    return 0;
}
//nvcc ./src/*.cu -o main -lcublas