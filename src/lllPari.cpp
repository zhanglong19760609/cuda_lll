#include<pari/pari.h>
#include<iostream>
#include<vector>
#include<fstream>
#include <sstream>
#include <chrono> 

std::vector<std::vector<double>> WriteArray(std::string fileName)
{
    std::vector<std::vector<double>> matrixALL{};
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
                std::vector<double > tmpV{};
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
int main()
{
    std::vector<std::vector<double>> matrix_init = WriteArray("./data/radomMatrix_1000.txt");
    pari_init(1024*1024*1200,2000);
    long num_row =1000;
    long num_col =1000;
    GEN p_matrix = zeromatcopy(num_row,num_col);
    for(int i=1;i<num_row+1;i++)
    {
        for(int j=1;j<num_col+1;j++)
        {
            gel(gel(p_matrix,j),i) = dbltor(matrix_init[i-1][j-1]);
        }
    }
    //qflll0(p_matrix,0);
     auto start = std::chrono::high_resolution_clock::now();
    pari_printf("%Ps\n",RgM_mul(p_matrix,qflll0(p_matrix,0))[1]);
    auto stop = std::chrono::high_resolution_clock::now();  
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count();
    printf("Elapsed time: %ld ms\n",duration );
    pari_close();
    return 0;
}//g++ ./src/lllPari.cpp -I /usr/local/pari15.15/include  -L /usr/local/pari15.15/lib -o lllpari -lpari