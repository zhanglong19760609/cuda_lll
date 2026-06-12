#ifndef _ALGLLL_H
#define _ALGLLL_H
#define DATATYPE float

#include<cuda_runtime.h>
#include<cublas_v2.h>
#include<fstream>
#include<stdio.h>
#include <vector>
#include <string>
#include <sstream>
#include <chrono> 
#include <math.h>

std::vector<std::vector<DATATYPE >> WriteArray(std::string fileName);
void genMatrixBase(long mat_row,long mat_dim,std::string filename);
void genCUDAMatrixBase();
void setDelta(DATATYPE Delta);
void InitOrgBases();
void sizeReduce(long k);
__global__ void getGramCoff(DATATYPE* device_vec_inner,DATATYPE* device_matrixlessk,DATATYPE* device_alpha, long k,long vec_dim);
void GramReduced(long k);
void swap(long k);
void reducedLLL();
void showkColOfBases(long k);
void FreeCuda();

#endif