#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;

Mat cropToNotebookGrid(const Mat& src) {
    if (src.empty()) return Mat();

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);

    Mat gridMask;
    adaptiveThreshold(
        gray,
        gridMask,
        255,
        ADAPTIVE_THRESH_GAUSSIAN_C,
        THRESH_BINARY_INV,
        21,
        4
    );

    Mat dilateKernel = getStructuringElement(MORPH_RECT, Size(3, 3));
    dilate(gridMask, gridMask, dilateKernel);

    Mat vertKernel = getStructuringElement(MORPH_RECT, Size(1, src.rows / 12));
    Mat vertLines;
    morphologyEx(gridMask, vertLines, MORPH_OPEN, vertKernel);

    int marginX = src.cols * 0.03;
    int gridLeft = marginX;
    int gridRight = src.cols - 1 - marginX;

    for (int x = marginX; x < src.cols / 2; ++x) {
        if (countNonZero(vertLines.col(x)) > src.rows * 0.25) {
            gridLeft = x;
            break;
        }
    }

    for (int x = src.cols - 1 - marginX; x > src.cols / 2; --x) {
        if (countNonZero(vertLines.col(x)) > src.rows * 0.25) {
            gridRight = x;
            break;
        }
    }

    if (gridRight <= gridLeft) {
        gridLeft = 0;
        gridRight = src.cols - 1;
    }

    Mat horizKernel = getStructuringElement(MORPH_RECT, Size(src.cols / 12, 1));
    Mat horizLines;
    morphologyEx(gridMask, horizLines, MORPH_OPEN, horizKernel);

    int marginY = src.rows * 0.02;
    int gridTop = marginY;
    int gridBottom = src.rows - 1 - marginY;
    int gridWidth = gridRight - gridLeft;

    for (int y = marginY; y < src.rows / 2; ++y) {
        Mat rowSegment = horizLines.row(y).colRange(gridLeft, gridRight);
        if (countNonZero(rowSegment) > gridWidth * 0.25) {
            gridTop = y;
            break;
        }
    }

    for (int y = src.rows - 1 - marginY; y > src.rows / 2; --y) {
        Mat rowSegment = horizLines.row(y).colRange(gridLeft, gridRight);
        if (countNonZero(rowSegment) > gridWidth * 0.25) {
            gridBottom = y;
            break;
        }
    }

    if (gridBottom <= gridTop) {
        gridTop = 0;
        gridBottom = src.rows - 1;
    }

    Rect finalCrop(gridLeft, gridTop, gridRight - gridLeft + 1, gridBottom - gridTop + 1);
    return src(finalCrop).clone();
}

int main()
{
    setlocale(LC_ALL, "Russian");
    Mat img = imread("D:\\prog c++\\vvpd\\croper\\x64\\Debug\\notebook.jpg");
    if (img.empty()) {
        cerr << "Ошибка: не удалось загрузить изображение!" << endl;
        return -1;
    }

    Mat cropped = cropToNotebookGrid(img);

    imwrite("cropped_grid.jpg", cropped);
    cout << "Готово! Обрезано по границам клеток." << endl;

    return 0;
}
