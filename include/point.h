#ifndef POINT_H
#define POINT_H

#include <iostream>

class Point {
   public:
    double x = 0.0;

    double y = 0.0;

    double z = 0.0;

    std::size_t num = 0;

    Point() = default;

    Point(double new_x, double new_y, double new_z)
        : x(new_x), y(new_y), z(new_z) {}

    [[nodiscard]]
    bool inside(double left_x, double right_x, double left_y, double right_y,
                double left_z, double right_z) const {
        return x >= left_x && x <= right_x && y >= left_y && y <= right_y &&
               z >= left_z && z <= right_z;
    }

    [[nodiscard]]
    double calculateSquareNorm() const {
        return (x * x) + (y * y) + (z * z);
    }
};

#endif
