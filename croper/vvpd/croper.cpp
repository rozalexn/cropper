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
        15,
        7
    );

    int gridLeft = 0;
    Mat vertKernel = getStructuringElement(MORPH_RECT, Size(1, src.rows / 6));
    Mat vertLines;
    morphologyEx(gridMask, vertLines, MORPH_OPEN, vertKernel);

    int startX = src.cols * 0.02;
    for (int x = startX; x < src.cols / 2; ++x) {
        int whiteCount = countNonZero(vertLines.col(x));
        if (whiteCount > src.rows * 0.35) {
            gridLeft = x;
            break;
        }
    }

    Rect rightOfMargin(gridLeft, 0, src.cols - gridLeft, src.rows);
    Mat cleanMask = gridMask(rightOfMargin).clone();

    Mat openKernel = getStructuringElement(MORPH_RECT, Size(2, 2));
    morphologyEx(cleanMask, cleanMask, MORPH_OPEN, openKernel);

    Mat closeKernel = getStructuringElement(MORPH_RECT, Size(10, 10));
    morphologyEx(cleanMask, cleanMask, MORPH_CLOSE, closeKernel);

    vector<vector<Point>> contours;
    findContours(cleanMask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    Rect innerRect(0, 0, cleanMask.cols, cleanMask.rows);
    double maxArea = 0;
    for (const auto& contour : contours) {
        double area = contourArea(contour);
        if (area > maxArea) {
            maxArea = area;
            innerRect = boundingRect(contour);
        }
    }

    Rect finalCrop(
        gridLeft + innerRect.x,
        innerRect.y,
        innerRect.width,
        innerRect.height
    );

    return src(finalCrop).clone();
}

int main() {
    Mat img = imread("notebook.jpg");
    if (img.empty()) {
        cerr << "Ошибка: не удалось загрузить изображение!" << endl;
        return -1;
    }

    Mat cropped = cropToNotebookGrid(img);

    imwrite("cropped_grid.jpg", cropped);
    cout << "Готово! Обрезано по границам клеток." << endl;

    return 0;
}
