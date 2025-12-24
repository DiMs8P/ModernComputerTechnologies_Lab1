#include "../include/directProblem.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

const double MIDPOINT_DIVISOR = 2.0;

void FiniteElement::calculateFiniteElementComponents() {
    const double x_step = nodes[1]->x - nodes[0]->x;
    const double y_step = nodes[2]->y - nodes[0]->y;
    const double z_step = nodes[4]->z - nodes[0]->z;

    mes = x_step * y_step * z_step;

    barycenter = Point(nodes[0]->x + (x_step / MIDPOINT_DIVISOR),
                       nodes[0]->y + (y_step / MIDPOINT_DIVISOR),
                       nodes[0]->z + (z_step / MIDPOINT_DIVISOR));

    const std::vector<double> gauss_points_1d = {-sqrt(3.0 / 5.0), 0.0,
                                                 sqrt(3.0 / 5.0)};

    const std::vector<double> gauss_weights_1d = {5.0 / 9.0, 8.0 / 9.0,
                                                  5.0 / 9.0};

    for (std::size_t i = 0; i < 3; i++) {
        for (std::size_t j = 0; j < 3; j++) {
#pragma unroll 4
            for (std::size_t k = 0; k < 3; k++) {
                gauss_weights.at(((i * 3 + j) * 3) + k) = gauss_weights_1d[i] *
                                                          gauss_weights_1d[j] *
                                                          gauss_weights_1d[k];

                gauss_points.at(((i * 3 + j) * 3) + k) = Point(
                    gauss_points_1d[i], gauss_points_1d[j], gauss_points_1d[k]);
            }
        }
    }

    jacobian = mes / pow(MIDPOINT_DIVISOR, 3);

#pragma unroll 4
    for (std::size_t j = 0; j < GAUSS_COMPONENTS_COUNT; j++) {
        gauss_points.at(j).x =
            (gauss_points.at(j).x + 1.0) * x_step / MIDPOINT_DIVISOR +
            nodes[0]->x;
        gauss_points.at(j).y =
            (gauss_points.at(j).y + 1.0) * y_step / MIDPOINT_DIVISOR +
            nodes[0]->y;
        gauss_points.at(j).z =
            (gauss_points.at(j).z + 1.0) * z_step / MIDPOINT_DIVISOR +
            nodes[0]->z;
    }
}

Point FiniteElement::getB(const Point& point) const {
    Point result(0, 0, 0);

#pragma unroll 4
    for(std::size_t i = 0; i < GAUSS_COMPONENTS_COUNT; i++) {
        const double gauss_to_point_x_coordinate = point.x - gauss_points.at(i).x;
        const double gauss_to_point_y_coordinate = point.y - gauss_points.at(i).y;
        const double gauss_to_point_z_coordinate = point.z - gauss_points.at(i).z;

        const double gauss_to_point_distance = sqrt(
            (gauss_to_point_x_coordinate * gauss_to_point_x_coordinate) +
            (gauss_to_point_y_coordinate * gauss_to_point_y_coordinate) +
            (gauss_to_point_z_coordinate * gauss_to_point_z_coordinate)
        );

        const double field_constant = jacobian * gauss_weights.at(i) / 
            (4.0 * M_PI * gauss_to_point_distance * gauss_to_point_distance * gauss_to_point_distance);

        const double x_field_part = field_constant * (
            vector_of_magnetization.x * (3.0 * pow(gauss_to_point_x_coordinate, 2) / pow(gauss_to_point_distance, 2) - 1.0)  +
            vector_of_magnetization.y * (3.0 * gauss_to_point_x_coordinate * gauss_to_point_y_coordinate / pow(gauss_to_point_distance, 2)) +
            vector_of_magnetization.z * (3.0 * gauss_to_point_x_coordinate * gauss_to_point_z_coordinate / pow(gauss_to_point_distance, 2))
        );

        const double y_field_part = field_constant * (
            vector_of_magnetization.x * (3.0 * gauss_to_point_x_coordinate * gauss_to_point_y_coordinate / pow(gauss_to_point_distance, 2)) +
            vector_of_magnetization.y * (3.0 * pow(gauss_to_point_y_coordinate, 2) / pow(gauss_to_point_distance, 2) - 1.0) +
            vector_of_magnetization.z * (3.0 * gauss_to_point_y_coordinate * gauss_to_point_z_coordinate / pow(gauss_to_point_distance, 2))
        );

        const double z_field_part = field_constant * (
            vector_of_magnetization.x * (3.0 * gauss_to_point_x_coordinate * gauss_to_point_z_coordinate / pow(gauss_to_point_distance, 2)) +
            vector_of_magnetization.y * (3.0 * gauss_to_point_y_coordinate * gauss_to_point_z_coordinate / pow(gauss_to_point_distance, 2)) +
            vector_of_magnetization.z * (3.0 * pow(gauss_to_point_z_coordinate, 2) / pow(gauss_to_point_distance, 2) - 1.0)
        );

        result.x = result.x + x_field_part;
        result.y = result.y + y_field_part;
        result.z = result.z + z_field_part;
    }

    return result;
}

bool Inclusion::isInsideInclusion(FiniteElement& finite_element) const {
    return finite_element.barycenter.x >= minimum_x_coordinate &&
           finite_element.barycenter.x <= maximum_x_coordinate &&
           finite_element.barycenter.y >= minimum_y_coordinate &&
           finite_element.barycenter.y <= maximum_y_coordinate &&
           finite_element.barycenter.z >= minimum_z_coordinate &&
           finite_element.barycenter.z <= maximum_z_coordinate;
}

Point Area::getB(const Point& point) const {
    Point result(0, 0, 0);

#pragma unroll 4
    for (const auto& cube : finite_elements) {
    const Point b_at_point = cube.getB(point);
    result.x = result.x + b_at_point.x;
    result.y = result.y + b_at_point.y;
    result.z = result.z + b_at_point.z;
}
    return result;
}

double Area::getABSB(const Point& point) const {
    const Point result_b = getB(point);

    return sqrt((result_b.x * result_b.x) + (result_b.y * result_b.y) + (result_b.z * result_b.z));
}

void Area::inputAreaData(const std::string& input_file_name) {
    std::ifstream area_input_file(input_file_name);

    area_input_file >> left_x_coordinate >> right_x_coordinate;
    area_input_file >> left_y_coordinate >> right_y_coordinate;
    area_input_file >> left_z_coordinate >> right_z_coordinate;
    area_input_file >> x_segments_count >> y_segments_count >> z_segments_count;
    area_input_file >> inclusions_count;

    inclusions.resize(inclusions_count);
    finite_elements.resize(x_segments_count * y_segments_count *
                           z_segments_count);
    nodes.resize((x_segments_count + 1) * (y_segments_count + 1) *
                 (z_segments_count + 1));

#pragma unroll 4
    for (std::size_t i = 0; i != inclusions_count; i++) {
        double min_x_coord = 0.0;
        double max_x_coord = 0.0;
        double min_y_coord = 0.0;
        double max_y_coord = 0.0;
        double min_z_coord = 0.0;
        double max_z_coord = 0.0;
        double x_value = 0.0;
        double y_value = 0.0;
        double z_value = 0.0;

        area_input_file >> min_x_coord >> max_x_coord >> min_y_coord >>
            max_y_coord >> min_z_coord >> max_z_coord >> x_value >> y_value >>
            z_value;

        inclusions[i] = Inclusion(std::make_tuple(min_x_coord, max_x_coord),
                                  std::make_tuple(min_y_coord, max_y_coord),
                                  std::make_tuple(min_z_coord, max_z_coord),
                                  {x_value, y_value, z_value});
    }

    area_input_file.close();
}

void Area::generateAreaNodes() {
    const double x_step = (right_x_coordinate - left_x_coordinate) /
                          static_cast<int>(x_segments_count);

    const double y_step = (right_y_coordinate - left_y_coordinate) /
                          static_cast<int>(y_segments_count);

    const double z_step = (right_z_coordinate - left_z_coordinate) /
                          static_cast<int>(z_segments_count);

    for (std::size_t i = 0, node_index = 0; i <= x_segments_count; i++) {
        const double current_x_coordinate =
            left_x_coordinate + (x_step * static_cast<double>(i));

        for (std::size_t j = 0; j <= y_segments_count; j++) {
            const double current_y_coordinate =
                left_y_coordinate + (y_step * static_cast<double>(j));

#pragma unroll 4
            for (std::size_t k = 0; k <= z_segments_count; k++) {
                const double current_z_coordinate =
                    left_z_coordinate + (z_step * static_cast<double>(k));

                nodes[node_index++] = {current_x_coordinate,
                                       current_y_coordinate,
                                       current_z_coordinate};
            }
        }
    }
}

void Area::calculateFiniteElementNodes(
    std::size_t cube_index,
    std::tuple<std::size_t, std::size_t, std::size_t> indexes) {
    auto& cube = finite_elements[cube_index];

    const std::size_t x_index = std::get<0>(indexes);
    const std::size_t y_index = std::get<1>(indexes);
    const std::size_t z_index = std::get<2>(indexes);

#pragma unroll 4
    for (std::size_t node_index = 0; node_index < NODE_OFFSETS.size();
         ++node_index) {
        auto [node_x_direction, node_y_direction, node_z_direction] =
            NODE_OFFSETS.at(node_index);

        cube.nodes.at(node_index) =
            &nodes[(((x_index + node_x_direction) * (y_segments_count + 1) +
                     (y_index + node_y_direction)) *
                    (z_segments_count + 1)) +
                   (z_index + node_z_direction)];
    }
}

void Area::calculateFiniteElementNeighbors(
    std::size_t cube_index,
    std::tuple<std::size_t, std::size_t, std::size_t> indexes) {
    auto& cube = finite_elements[cube_index];

    const std::size_t x_index = std::get<0>(indexes);
    const std::size_t y_index = std::get<1>(indexes);
    const std::size_t z_index = std::get<2>(indexes);

#pragma unroll 4
    for (std::size_t neighbor_index = 0;
         neighbor_index < NEIGHBOR_OFFSETS.size(); ++neighbor_index) {
        auto [neighbor_x_direction, neighbor_y_direction,
              neighbor_z_direction] = NEIGHBOR_OFFSETS.at(neighbor_index);

        const std::size_t temp_i = x_index + neighbor_x_direction;
        const std::size_t temp_j = y_index + neighbor_y_direction;
        const std::size_t temp_k = z_index + neighbor_z_direction;

        if (temp_i < x_segments_count && temp_j < y_segments_count &&
            temp_k < z_segments_count) {
            cube.neighbors.at(neighbor_index) =
                &finite_elements[((temp_i * y_segments_count + temp_j) *
                                  z_segments_count) +
                                 temp_k];
        }
    }
}

void Area::generateArea(const std::string& input_file_name) {
    inputAreaData(input_file_name);

    generateAreaNodes();

    for (std::size_t i = 0, cube_index = 0; i < x_segments_count; i++) {
        for (std::size_t j = 0; j < y_segments_count; j++) {
            for (std::size_t k = 0; k < z_segments_count; k++) {
                calculateFiniteElementNodes(cube_index,
                                            std::make_tuple(i, j, k));

                finite_elements[cube_index].calculateFiniteElementComponents();

#pragma unroll 4
                for (const auto& inclusion : inclusions) {
                    if (inclusion.isInsideInclusion(
                            finite_elements[cube_index])) {
                        finite_elements[cube_index].vector_of_magnetization =
                            inclusion.vector_of_magnetization;
                    }
                }

                calculateFiniteElementNeighbors(cube_index,
                                                std::make_tuple(i, j, k));

                finite_elements[cube_index++].finite_elements_count =
                    cube_index;
            }
        }
    }

#pragma unroll 4
    for (auto& cube : finite_elements) {
        cube.calculateFiniteElementComponents();
    }
}