#include "../include/algLLL.h"

long matrix_dim;
long matrix_row;
size_t sizeMoc;
size_t sizeCoc; 

DATATYPE* matrix_base;
DATATYPE* matrix_orgbase;
DATATYPE* matrix_mu;
DATATYPE* vec_orgnorm;

DATATYPE* device_matrix_base;
DATATYPE* device_matrix_orgbase;
DATATYPE* device_size_col_k;
DATATYPE* device_gram_col_base_k;

DATATYPE delta=0.75;
cublasHandle_t handle;
//cublasHandle_t handle_1,handle_2;
cudaStream_t stream_1;
cudaStream_t stream_2;

std::vector<std::vector<DATATYPE>> WriteArray(std::string fileName)
{
    std::vector<std::vector<DATATYPE>> matrixALL{};
    int row = 0;
 
    std::ifstream fileStream;
    std::string tmp;
    int count = 0;// 行数计数器

    fileStream.open(fileName, std::ios::in);//ios::in 表示以只读的方式读取文件
 
    if (fileStream.fail())//文件打开失败:返回0
    {
        printf("no file\n");
    } else//文件存在
    {
        while (getline(fileStream, tmp, '\n'))//读取一行
        {
            //std::cout<<tmp<<std::endl;
            if(count==0){
                row = stoi(tmp);
            }else{
                std::vector<DATATYPE > tmpV{};
                std::istringstream is(tmp);
                for(int i=0;i<row;i++){
                    std::string str_tmp;
                    is>>str_tmp;
                   tmpV.push_back(std::stod(str_tmp));
                }
                matrixALL.push_back(tmpV);
            }
            count++;
        }
        fileStream.close();
    }
 

    return matrixALL;
}
void genMatrixBase(long mat_row,long mat_dim,std::string filename)
{
    matrix_dim = mat_dim;
    matrix_row = mat_row;
    sizeMoc = sizeof(DATATYPE)*matrix_dim*matrix_row;
    sizeCoc = sizeof(DATATYPE)*matrix_row;

    matrix_base =new DATATYPE[matrix_dim*matrix_row];
    matrix_orgbase = new DATATYPE[matrix_dim*matrix_row];
    matrix_mu =new DATATYPE[matrix_dim*matrix_row];

    std::vector<std::vector<DATATYPE>> vector_bases = WriteArray(filename);
    for(long i=0;i<mat_row;i++)
    {
        for(long j=0;j<mat_dim;j++)
        { 
            matrix_base[i*mat_row+j] =vector_bases[j][i];    
        }
    }
}

void genCUDAMatrixBase()
{
    cublasCreate(&handle);
    
    cudaMalloc((void**)&device_matrix_base,sizeMoc);
    cudaMalloc((void**)&device_matrix_orgbase,sizeMoc);
    cudaMalloc((void**)&device_size_col_k,sizeCoc);
    cudaMalloc((void**)&device_gram_col_base_k,sizeCoc);
    
    cudaMemcpy(device_matrix_base,matrix_base,sizeMoc,cudaMemcpyHostToDevice);
    

}
void setDelta(DATATYPE Delta)
{
    delta = Delta;
    vec_orgnorm=new DATATYPE[matrix_row];
}
void InitOrgBases()
{
    cudaMemcpy(device_matrix_orgbase,device_matrix_base,sizeCoc,cudaMemcpyDeviceToDevice);
    cublasSnrm2(handle,matrix_row,device_matrix_orgbase,1,&vec_orgnorm[0]);
}
void sizeReduce(long k)
{
    DATATYPE innerP_result =0.0;
    DATATYPE mu_kj=0;
    DATATYPE ap_mu_kj;
     
    cublasSetVector(matrix_row,sizeof(DATATYPE),device_matrix_base+k*matrix_row,\
     1,device_size_col_k,1);
     

    for(long j=k-1;j>=0;j--)
    {
       cublasSdot(handle,matrix_row,device_size_col_k,1,device_matrix_orgbase+j*matrix_row,1,&innerP_result);

       mu_kj = (innerP_result)/(pow(vec_orgnorm[j],2));
        
       ap_mu_kj =std::floor(mu_kj+0.5)*(-1);
       matrix_mu[k*matrix_dim+j]=mu_kj+ap_mu_kj;
       
       cublasSaxpy(handle,matrix_row,&ap_mu_kj,device_matrix_base+j*matrix_row,1,device_size_col_k,1);
    }
    
    cudaMemcpy(device_matrix_base+k*matrix_row,device_size_col_k,sizeCoc,cudaMemcpyDeviceToDevice);
}
__global__ void getGramCoff(DATATYPE* device_vec_inner,DATATYPE* device_matrixlessk,DATATYPE* device_alpha, long k,long vec_dim)
{
   long id = threadIdx.x + blockDim.x*blockIdx.x;
   //printf("ccccidx is %ld\n",id);
   if (id<k)
   {
    device_alpha[id] = (-1)*device_vec_inner[id]/(device_matrixlessk[id*k+id]);
   }
   
}
void GramReduced(long k)
{
  
    DATATYPE* device_vec_alpha;
    DATATYPE* device_matrix_lessk;
    DATATYPE* device_inner_result;
    DATATYPE* device_matrix_lesskmullessk;
   
    cudaMalloc((void**)&device_matrix_lessk,sizeCoc*k);
    cudaMalloc((void**)&device_inner_result,sizeof(DATATYPE)*k);
    cudaMalloc((void**)&device_matrix_lesskmullessk,sizeof(DATATYPE)*k*k);
    cudaMalloc((void**)&device_vec_alpha,sizeof(DATATYPE)*k);
    

    cudaMemcpy(device_matrix_lessk,device_matrix_orgbase,sizeCoc*k,cudaMemcpyDeviceToDevice);
    cudaMemcpy(device_gram_col_base_k,device_matrix_base+k*matrix_row,sizeCoc,cudaMemcpyDeviceToDevice);
    DATATYPE a =1;
    DATATYPE b =0;

    DATATYPE a_gemv=1;
    DATATYPE b_gemv=1;
    
    cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,1,k,matrix_row,&a,device_gram_col_base_k,\
    1,device_matrix_lessk,matrix_row,&b,device_inner_result,1);
    cublasSsyrk(handle,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,k,matrix_row,&a,\
    device_matrix_lessk,matrix_row,&b,device_matrix_lesskmullessk,k);
    getGramCoff<<<4,512>>>(device_inner_result,device_matrix_lesskmullessk,device_vec_alpha,k,matrix_dim);
    cublasSgemv(handle,CUBLAS_OP_N,matrix_row,k,&a_gemv,device_matrix_lessk,matrix_row,device_vec_alpha,1,&b_gemv,device_size_col_k,1);
    cudaMemcpy(device_matrix_orgbase+k*matrix_row,device_size_col_k,sizeCoc,cudaMemcpyDeviceToDevice);
    cublasSnrm2(handle,matrix_row,device_matrix_orgbase+k*matrix_row,1,&vec_orgnorm[k]);
    
    cudaFree(device_vec_alpha);
    cudaFree(device_inner_result);
    cudaFree(device_matrix_lessk);
    cudaFree(device_matrix_lesskmullessk);
}
void swap(long k)
{
    cublasSswap(handle,matrix_row,device_matrix_base+k*matrix_row,1,device_matrix_base+(k-1)*matrix_row,1);
}
void reducedLLL()
{
  long k=1;
  while(k<matrix_dim)
  {
    printf("k is %ld\n",k);
    if(k==1)
    {
         InitOrgBases();
    }   
    sizeReduce(k);
    GramReduced(k);         
    if(pow(vec_orgnorm[k],2.0)>=(delta-pow(matrix_mu[k*matrix_dim+k-1],2.0))*pow(vec_orgnorm[k-1],2.0))
    {
        k=k+1;
    }
    else
    {
       swap(k);
       k=std::max((int)k-1,1);
    }
 }
 cudaMemcpy(matrix_base,device_matrix_base,sizeMoc,cudaMemcpyDeviceToHost);
}
void showkColOfBases(long k)
{
    for(long i=0;i<matrix_dim;i++)
    {
        printf("%lf,",matrix_base[k*matrix_dim+i]);
    }
}
void FreeCuda()
{
    cudaFree(device_matrix_base);
    cudaFree(device_matrix_orgbase);
    cudaFree(device_size_col_k);
    cudaFree(device_gram_col_base_k);
    cublasDestroy(handle);
    //cublasDestroy(handle_1);
    //cublasDestroy(handle_2);
    
}