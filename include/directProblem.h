#ifndef DIRECT_H
#define DIRECT_H

#include <array>
#include <iostream>
#include <string>
#include <vector>

#include "../include/point.h"

const int FINITE_ELEMENT_NODES_COUNT = 8;
const int FINITE_ELEMENT_NEIGHBOURS_COUNT = 6;
const int GAUSS_COMPONENTS_COUNT = 27;

constexpr std::array<std::tuple<int, int, int>, FINITE_ELEMENT_NODES_COUNT>
    NODE_OFFSETS = {std::make_tuple(0, 0, 0), std::make_tuple(1, 0, 0),
                    std::make_tuple(0, 1, 0), std::make_tuple(1, 1, 0),
                    std::make_tuple(0, 0, 1), std::make_tuple(1, 0, 1),
                    std::make_tuple(0, 1, 1), std::make_tuple(1, 1, 1)};

constexpr std::array<std::tuple<int, int, int>, FINITE_ELEMENT_NEIGHBOURS_COUNT>
    NEIGHBOR_OFFSETS = {std::make_tuple(-1, 0, 0), std::make_tuple(1, 0, 0),
                        std::make_tuple(0, -1, 0), std::make_tuple(0, 1, 0),
                        std::make_tuple(0, 0, -1), std::make_tuple(0, 0, 1)};

class FiniteElement {
   public:
    std::array<Point*, FINITE_ELEMENT_NODES_COUNT> nodes{};

    std::array<FiniteElement*, FINITE_ELEMENT_NEIGHBOURS_COUNT> neighbors{};

    std::array<Point, GAUSS_COMPONENTS_COUNT> gauss_points;

    std::array<double, GAUSS_COMPONENTS_COUNT> gauss_weights{};

    Point barycenter;

    Point vector_of_magnetization;

    double mes = 0.0;

    double jacobian = 0.0;

    std::size_t finite_elements_count{};

    FiniteElement() {
        nodes.fill(nullptr);
        neighbors.fill(nullptr);
    }

    void calculateFiniteElementComponents();

    [[nodiscard]]
    Point getB(const Point& point) const;
};

class Inclusion {
   public:
    double minimum_x_coordinate = 0.0, maximum_x_coordinate = 0.0;

    double minimum_y_coordinate = 0.0, maximum_y_coordinate = 0.0;

    double minimum_z_coordinate = 0.0, maximum_z_coordinate = 0.0;

    Point vector_of_magnetization;

    Inclusion() = default;

    Inclusion(std::tuple<double, double> x_range,
              std::tuple<double, double> y_range,
              std::tuple<double, double> z_range, const Point& vec)
        : minimum_x_coordinate(std::get<0>(x_range)),
          maximum_x_coordinate(std::get<1>(x_range)),
          minimum_y_coordinate(std::get<0>(y_range)),
          maximum_y_coordinate(std::get<1>(y_range)),
          minimum_z_coordinate(std::get<0>(z_range)),
          maximum_z_coordinate(std::get<1>(z_range)),
          vector_of_magnetization(vec) {}

    [[nodiscard]]
    bool isInsideInclusion(FiniteElement& finite_element) const;
};

class Area {
   public:
    std::vector<Point> nodes;
    std::vector<FiniteElement> finite_elements;
    std::vector<Inclusion> inclusions;

    std::size_t inclusions_count = 0;

    double left_x_coordinate = 0.0;
    double right_x_coordinate = 0.0;

    double left_y_coordinate = 0.0;
    double right_y_coordinate = 0.0;

    double left_z_coordinate = 0.0;
    double right_z_coordinate = 0.0;

    std::size_t x_segments_count = 0;
    std::size_t y_segments_count = 0;
    std::size_t z_segments_count = 0;

    [[nodiscard]]
    Point getB(const Point& point) const;

    [[nodiscard]]
    double getABSB(const Point& point) const;

    void inputAreaData(const std::string& input_file_name);

    void calculateFiniteElementNodes(
        std::size_t cube_index,
        std::tuple<std::size_t, std::size_t, std::size_t> indexes);

    void calculateFiniteElementNeighbors(
        std::size_t cube_index,
        std::tuple<std::size_t, std::size_t, std::size_t> indexes);

    void generateAreaNodes();

    void generateArea(const std::string& input_file_name);
};

#endif
