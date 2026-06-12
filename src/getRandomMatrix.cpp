#include <iostream>
#include <vector>
#include <random>

// 生成随机矩阵的函数
std::vector<std::vector<int>> generateRandomMatrix(int rows, int cols, int minValue, int maxValue) {
    // 创建一个随机数引擎和分布
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(minValue, maxValue);

    // 创建一个二维向量来表示矩阵
    std::vector<std::vector<int>> matrix(rows, std::vector<int>(cols));

    // 填充矩阵的每个元素为随机数
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            matrix[i][j] = dis(gen);
        }
    }

    return matrix;
}

// 打印矩阵的函数
void printMatrix(const std::vector<std::vector<int>>& matrix) {
    for (const auto& row : matrix) {
        int position=0;
        for (int element : row) {
            if(position==(row.size()-1))
            {
                std::cout << element << "\\";
            }
            else
            {
                std::cout << element << " ";
            }
            position++;
        }
        std::cout << std::endl;
    }
}

int main() {
    int rows = 1000;  // 矩阵的行数
    int cols = 1000;  // 矩阵的列数
    int minValue = -1000;  // 随机数的最小值
    int maxValue = 1000; // 随机数的最大值

    // 生成随机矩阵
    std::vector<std::vector<int>> randomMatrix = generateRandomMatrix(rows, cols, minValue, maxValue);

    // 打印随机矩阵
    printMatrix(randomMatrix);

    return 0;
}