#include "../include/inverseProblem.h"

#include <filesystem>
#include <sstream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

const double FIELD_CONSTANT = 3.0;

void MagneticProblem::inputReceiversData(
    const std::string& input_receivers_data_file_name, int i) {
    std::filesystem::path dir = "./dataset/bx_analytical";
    std::ostringstream ss;
    ss << "bx_analytical_" << std::setw(4) << std::setfill('0') << i << ".txt";
    std::filesystem::path p = dir / ss.str();

    std::string analytic_b_file_name = p;

    std::ifstream input_file(input_receivers_data_file_name);

    input_file >> receivers_count;
    receivers.resize(receivers_count);

#pragma unroll 4
    for (auto& l_value : l_matrix) {
        l_value.resize(receivers_count);
    }

    std::ofstream output_file(analytic_b_file_name);

    #pragma unroll 4
    for (std::size_t i = 0; i < receivers_count; i++) {
        input_file >> receivers[i].first.x >> receivers[i].first.y >>
            receivers[i].first.z;

        receivers[i].second = area.getB(receivers[i].first);

        output_file << receivers[i].first.x << " " << receivers[i].second.x
                    << '\n';
    }

    input_file.close();
    output_file.close();
}

void MagneticProblem::inputProblemConfiguration(
    const std::string& input_configuration_data_file_name) {
    std::ifstream input_file(input_configuration_data_file_name);

    input_file >> use_alpha >> use_gamma >> alpha_start >> alpha_step >>
        alpha_coefficient >> gamma_start >> gamma_step >> gamma_coefficient >>
        gamma_difference;

    input_file.close();
}

void MagneticProblem::generateData(
    std::tuple<std::string, std::string, std::string> file_names, int i) {
    area.generateArea(std::get<0>(file_names));

    finite_elements_count = area.finite_elements.size();

    a_matrix.resize(3 * finite_elements_count);
    l_matrix.resize(3 * finite_elements_count);
    right_part.resize(3 * finite_elements_count);

    inputReceiversData(std::get<1>(file_names), i);

#pragma unroll 4
    for (auto& a_value : a_matrix) {
        a_value.resize(3 * finite_elements_count);
    }

    inputProblemConfiguration(std::get<2>(file_names));
}

void MagneticProblem::makeLMatrix() {
    for (std::size_t finite_element_index = 0;
         finite_element_index < finite_elements_count; finite_element_index++) {
        for (std::size_t receiver_index = 0; receiver_index < receivers_count;
             receiver_index++) {
            auto& finite_element = area.finite_elements[finite_element_index];

            auto& receiver = receivers[receiver_index];

            auto& l_row_0 = l_matrix[3 * finite_element_index][receiver_index];
            auto& l_row_1 =
                l_matrix[(3 * finite_element_index) + 1][receiver_index];
            auto& l_row_2 =
                l_matrix[(3 * finite_element_index) + 2][receiver_index];

#pragma unroll 4
            for (std::size_t gauss_point_index = 0;
                 gauss_point_index < GAUSS_COMPONENTS_COUNT;
                 gauss_point_index++) {
                auto& gauss_point =
                    finite_element.gauss_points.at(gauss_point_index);

                const double gauss_to_receiver_x_coordinate =
                    receiver.first.x - gauss_point.x;

                const double gauss_to_receiver_y_coordinate =
                    receiver.first.y - gauss_point.y;

                const double gauss_to_receiver_z_coordinate =
                    receiver.first.z - gauss_point.z;

                const double distance_gauss_to_receiver =
                    sqrt(pow(gauss_to_receiver_x_coordinate, 2) +
                         pow(gauss_to_receiver_y_coordinate, 2) +
                         pow(gauss_to_receiver_z_coordinate, 2));

                const double gauss_to_receiver_squared_x =
                    FIELD_CONSTANT * pow(gauss_to_receiver_x_coordinate, 2) /
                    pow(distance_gauss_to_receiver, 2);
                const double gauss_to_receiver_squared_y =
                    FIELD_CONSTANT * pow(gauss_to_receiver_y_coordinate, 2) /
                    pow(distance_gauss_to_receiver, 2);
                const double gauss_to_receiver_squared_z =
                    FIELD_CONSTANT * pow(gauss_to_receiver_z_coordinate, 2) /
                    pow(distance_gauss_to_receiver, 2);

                const double gauss_to_receiver_xy =
                    FIELD_CONSTANT * gauss_to_receiver_x_coordinate *
                    gauss_to_receiver_y_coordinate /
                    pow(distance_gauss_to_receiver, 2);
                const double gauss_to_receiver_yz =
                    FIELD_CONSTANT * gauss_to_receiver_y_coordinate *
                    gauss_to_receiver_z_coordinate /
                    pow(distance_gauss_to_receiver, 2);
                const double gauss_to_receiver_xz =
                    FIELD_CONSTANT * gauss_to_receiver_x_coordinate *
                    gauss_to_receiver_z_coordinate /
                    pow(distance_gauss_to_receiver, 2);

                const double field_coefficient =
                    finite_element.jacobian *
                    finite_element.gauss_weights.at(gauss_point_index) /
                    (4.0 * M_PI * pow(distance_gauss_to_receiver, 3));

                l_row_0.x +=
                    field_coefficient * (gauss_to_receiver_squared_x - 1.0);
                l_row_0.y += field_coefficient * gauss_to_receiver_xy;
                l_row_0.z += field_coefficient * gauss_to_receiver_xz;

                l_row_1.x += field_coefficient * gauss_to_receiver_xy;
                l_row_1.y +=
                    field_coefficient * (gauss_to_receiver_squared_y - 1.0);
                l_row_1.z += field_coefficient * gauss_to_receiver_yz;

                l_row_2.x += field_coefficient * gauss_to_receiver_xz;
                l_row_2.y += field_coefficient * gauss_to_receiver_yz;
                l_row_2.z +=
                    field_coefficient * (gauss_to_receiver_squared_z - 1.0);
            }
        }
    }
}

void MagneticProblem::makeAMatrix() {
    for (std::size_t first_index = 0; first_index < a_matrix.size();
         first_index++) {
        for (std::size_t second_index = 0;
             second_index < a_matrix[first_index].size(); second_index++) {
            a_matrix[first_index][second_index] = 0.0;
#pragma unroll 4
            for (std::size_t i = 0; i < receivers_count; i++) {
                a_matrix[first_index][second_index] +=
                    l_matrix[first_index][i].x * l_matrix[second_index][i].x +
                    l_matrix[first_index][i].y * l_matrix[second_index][i].y +
                    l_matrix[first_index][i].z * l_matrix[second_index][i].z;
            }
        }
    }
}

void MagneticProblem::makeBVector() {
    for (std::size_t first_index = 0; first_index < right_part.size();
         first_index++) {
        right_part[first_index] = 0.0;
#pragma unroll 4
        for (std::size_t i = 0; i < receivers_count; i++) {
            right_part[first_index] +=
                l_matrix[first_index][i].x * receivers[i].second.x +
                l_matrix[first_index][i].y * receivers[i].second.y +
                l_matrix[first_index][i].z * receivers[i].second.z;
        }
    }
}

void MagneticProblem::outputSolution(const std::vector<double>& solution,
                                     const std::string& filename) {
    FiniteElement* finite_element = nullptr;

#pragma unroll 4
    for (std::size_t i = 0;
         i < area.finite_elements.size() && (finite_element == nullptr); i++) {
        const double eps = 1e-12;

        const Point center_coordinate(2500.0, 0.0, -750.0);

        if (area.finite_elements[i].nodes[0]->x <= center_coordinate.x + eps &&
            area.finite_elements[i].nodes[1]->x >= center_coordinate.x - eps &&
            area.finite_elements[i].nodes[0]->y <= center_coordinate.y + eps &&
            area.finite_elements[i].nodes[2]->y >= center_coordinate.y - eps &&
            area.finite_elements[i].nodes[0]->z <= center_coordinate.z + eps &&
            area.finite_elements[i].nodes[4]->z >= center_coordinate.z - eps) {
            finite_element = &(area.finite_elements[i]);
        }
    }

#pragma unroll 4
    while (finite_element->neighbors[0] != nullptr) {
        finite_element = finite_element->neighbors[0];
    }

#pragma unroll 4
    while (finite_element->neighbors[FINITE_ELEMENT_NEIGHBOURS_COUNT - 1] !=
           nullptr) {
        finite_element =
            finite_element->neighbors[FINITE_ELEMENT_NEIGHBOURS_COUNT - 1];
    }

    std::ofstream output_file(filename);

    bool end_z = false;

    while (!end_z) {
        bool end_x = false;

        FiniteElement* current_finite_element = finite_element;

#pragma unroll 4
        while (!end_x) {
            output_file
                << solution[current_finite_element->finite_elements_count * 3]
                << " ";

            current_finite_element = current_finite_element->neighbors[1];

            if (current_finite_element == nullptr) {
                end_x = true;
            }
        }

        output_file << '\n';

        finite_element = finite_element->neighbors[4];

        if (finite_element == nullptr) {
            end_z = true;
        }
    }

    output_file.close();
}

void MagneticProblem::outputResults(const std::vector<double>& slae_solution, int i) {
    std::filesystem::path dir1 = "./dataset/bx_calculated";
    std::ostringstream ss1;
    ss1 << "bx_calculated_" << std::setw(4) << std::setfill('0') << i << ".txt";
    std::filesystem::path p1 = dir1 / ss1.str();

    std::string calculated_b_file_name = p1;

    std::ofstream output_file(calculated_b_file_name);

#pragma unroll 4
    for (std::size_t i = 0; i < receivers_count; i++) {
        output_file << receivers[i].first.x << " "
                    << area.getB(receivers[i].first).x << '\n';
    }

    output_file.close();

    std::filesystem::path dir2 = "./dataset/output";
    std::ostringstream ss2;
    ss2 << "output_" << std::setw(4) << std::setfill('0') << i << ".txt";
    std::filesystem::path p2 = dir2 / ss2.str();

    std::string output_file_name = p2;

    outputSolution(slae_solution, output_file_name);
}

void MagneticProblem::normalizeSLAERow(std::vector<std::vector<double>>& matrix,
                                       std::vector<double>& right_part,
                                       std::size_t row) {
    const double diagonal = matrix[row][row];
    right_part[row] /= diagonal;

#pragma unroll 4
    for (std::size_t col = row; col < matrix.size(); col++) {
        matrix[row][col] /= diagonal;
    }
}

void MagneticProblem::solveSLAE(std::vector<std::vector<double>>& matrix,
                                std::vector<double>& right_part,
                                std::vector<double>& solution) {
    const std::size_t matrix_size = matrix.size();

    for (std::size_t i = 0; i < matrix_size; i++) {
        if (matrix[i][i] == 0.0) {
            bool flag = false;
            for (std::size_t j = i + 1; j < matrix_size && !flag; j++) {
                if (matrix[j][i] != 0.0) {
#pragma unroll 4
                    for (size_t k = i; k < matrix_size; k++) {
                        std::swap(matrix[i][k], matrix[j][k]);
                    }

                    std::swap(right_part[i], right_part[j]);
                    flag = true;
                }
            }
        }

        normalizeSLAERow(matrix, right_part, i);

        for (std::size_t j = i + 1; j < matrix_size; j++) {
            right_part[j] -= right_part[i] * matrix[j][i];

#pragma unroll 4
            for (std::size_t k = matrix_size - 1, kk = matrix_size; kk > i;
                 k--, kk--) {
                matrix[j][k] -= matrix[i][k] * matrix[j][i];
            }
        }
    }

    for (std::size_t i = matrix_size - 1; i > 0; i--) {
#pragma unroll 4
        for (std::size_t j = i - 1, jj = i; jj > 0; j--, jj--) {
            right_part[j] -= matrix[j][i] * right_part[i];
        }
    }

    solution = right_part;
}

double MagneticProblem::calculateFunctional(
    const std::vector<double>& solution) {
    double result = 0.0;

#pragma unroll 4
    for (auto& finite_element : area.finite_elements) {
        finite_element.vector_of_magnetization =
            Point(solution[3 * finite_element.finite_elements_count],
                  solution[(3 * finite_element.finite_elements_count) + 1],
                  solution[(3 * finite_element.finite_elements_count) + 2]);
    }

#pragma unroll 4
    for (auto receiver : receivers) {
        const Point left_b = receiver.second;
        const Point right_b = area.getB(receiver.first);

        const Point distance = {left_b.x - right_b.x, left_b.y - right_b.y,
                                left_b.z - right_b.z};

        result += distance.x * distance.x + distance.y * distance.y +
                  distance.z * distance.z;
    }

    return result;
}

void MagneticProblem::iterateAlpha(
    std::vector<std::vector<double>>& a_matrix_backup,
    std::vector<double>& right_part_backup, std::vector<double>& slae_solution,
    double& previous_functional, double& current_functional) {
    alpha = alpha_start;

    std::size_t alpha_iteration = 0;

    current_functional = previous_functional =
        calculateFunctional(slae_solution);

    while (previous_functional * alpha_coefficient >= current_functional) {
        a_matrix_backup = a_matrix;
        right_part_backup = right_part;

#pragma unroll 4
        for (std::size_t i = 0; i < a_matrix.size(); i++) {
            a_matrix[i][i] += alpha;
        }

        solveSLAE(a_matrix_backup, right_part_backup, slae_solution);
        current_functional = calculateFunctional(slae_solution);

        alpha *= alpha_step;
        alpha_iteration++;
    }
    std::cout << "\nalpha_iterations: " << alpha_iteration << '\n';
    std::cout << "alpha = " << alpha << '\n';
}

void MagneticProblem::addGammaIncludes(
    std::vector<std::vector<double>>& a_matrix_backup) {
    for (std::size_t finite_element_index = 0;
         finite_element_index < finite_elements_count; finite_element_index++) {
        Point diagonal_includes;

        const std::size_t triple_finite_index = 3 * finite_element_index;
        double diagonal_includes_coefficient = 0.0;

        auto& finite_element = area.finite_elements[finite_element_index];

#pragma unroll 4
        for (std::size_t neighbor_index = 0;
             neighbor_index < FINITE_ELEMENT_NEIGHBOURS_COUNT;
             neighbor_index++) {
            auto& neighbor = finite_element.neighbors.at(neighbor_index);

            if (neighbor != nullptr) {
                const std::size_t gamma_index = neighbor->finite_elements_count;

                if (finite_element_index != gamma_index) {
                    const Point include = {
                        gamma[finite_element_index].x + gamma[gamma_index].x,
                        gamma[finite_element_index].y + gamma[gamma_index].y,
                        gamma[finite_element_index].z + gamma[gamma_index].z};

                    a_matrix_backup[triple_finite_index][gamma_index * 3] -=
                        include.x;

                    a_matrix_backup[triple_finite_index + 1]
                                   [(gamma_index * 3) + 1] -= include.y;

                    a_matrix_backup[triple_finite_index + 2]
                                   [(gamma_index * 3) + 2] -= include.z;

                    diagonal_includes.x += gamma[gamma_index].x;
                    diagonal_includes.y += gamma[gamma_index].y;
                    diagonal_includes.z += gamma[gamma_index].z;

                    diagonal_includes_coefficient++;
                }
            }
        }

        diagonal_includes.x +=
            diagonal_includes_coefficient * gamma[finite_element_index].x;
        diagonal_includes.y +=
            diagonal_includes_coefficient * gamma[finite_element_index].y;
        diagonal_includes.z +=
            diagonal_includes_coefficient * gamma[finite_element_index].z;

        a_matrix_backup[triple_finite_index][triple_finite_index] +=
            diagonal_includes.x;

        a_matrix_backup[triple_finite_index + 1][triple_finite_index + 1] +=
            diagonal_includes.y;

        a_matrix_backup[triple_finite_index + 2][triple_finite_index + 2] +=
            diagonal_includes.z;
    }
}

void MagneticProblem::calculateNewGamma(bool& is_changed) {
    for (std::size_t finite_element_index = 0;
         finite_element_index < finite_elements_count; finite_element_index++) {
        auto& finite_element = area.finite_elements[finite_element_index];

#pragma unroll 4
        for (std::size_t neighbor_index = 0;
             neighbor_index < FINITE_ELEMENT_NEIGHBOURS_COUNT;
             neighbor_index++) {
            auto& neighbor = finite_element.neighbors.at(neighbor_index);

            if (neighbor != nullptr) {
                const bool x_condition =
                    fabs(log10(finite_element.vector_of_magnetization.x) -
                         log10(neighbor->vector_of_magnetization.x)) > 1.0 &&
                    fabs(finite_element.vector_of_magnetization.x) >
                        gamma_difference &&
                    fabs(neighbor->vector_of_magnetization.x) >
                        gamma_difference;

                const bool y_condition =
                    fabs(log10(finite_element.vector_of_magnetization.y) -
                         log10(neighbor->vector_of_magnetization.y)) > 1.0 &&
                    fabs(finite_element.vector_of_magnetization.y) >
                        gamma_difference &&
                    fabs(neighbor->vector_of_magnetization.y) >
                        gamma_difference;

                const bool z_condition =
                    fabs(log10(finite_element.vector_of_magnetization.z) -
                         log10(neighbor->vector_of_magnetization.z)) > 1.0 &&
                    fabs(finite_element.vector_of_magnetization.z) >
                        gamma_difference &&
                    fabs(neighbor->vector_of_magnetization.z) >
                        gamma_difference;

                if (x_condition) {
                    gamma[finite_element_index].x *= gamma_step;
                    is_changed = true;
                }

                if (y_condition) {
                    gamma[finite_element_index].y *= gamma_step;
                    is_changed = true;
                }

                if (z_condition) {
                    gamma[finite_element_index].z *= gamma_step;
                    is_changed = true;
                }
            }
        }
    }
}

double MagneticProblem::calculateFunctionalAlphaGamma(
    const std::vector<double>& solution) {
    double functonal = calculateFunctional(solution);

#pragma unroll 4
    for (std::size_t i = 0; i < finite_elements_count; i++) {
        functonal += alpha * area.finite_elements[i]
                                 .vector_of_magnetization.calculateSquareNorm();
    }

    for (std::size_t finite_element_index = 0;
         finite_element_index < finite_elements_count; finite_element_index++) {
        Point sum(0.0, 0.0, 0.0);

        auto& finite_element = area.finite_elements[finite_element_index];

#pragma unroll 4
        for (std::size_t neighbor_index = 0;
             neighbor_index < FINITE_ELEMENT_NEIGHBOURS_COUNT;
             neighbor_index++) {
            auto& neighbor = finite_element.neighbors.at(neighbor_index);

            if (neighbor != nullptr) {
                const Point tmp = {finite_element.vector_of_magnetization.x -
                                       neighbor->vector_of_magnetization.x,
                                   finite_element.vector_of_magnetization.y -
                                       neighbor->vector_of_magnetization.y,
                                   finite_element.vector_of_magnetization.z -
                                       neighbor->vector_of_magnetization.z};

                sum.x += pow(tmp.x, 2);
                sum.y += pow(tmp.y, 2);
                sum.z += pow(tmp.z, 2);
            }
        }

        functonal += sum.x * gamma[finite_element_index].x +
                     sum.y * gamma[finite_element_index].y +
                     sum.z * gamma[finite_element_index].z;
    }

    return functonal;
}

void MagneticProblem::solveMagneticProblem(int i) {
    makeLMatrix();
    makeAMatrix();
    makeBVector();

    std::vector<std::vector<double>> a_matrix_backup(a_matrix);
    std::vector<double> right_part_backup(right_part);
    std::vector<double> slae_solution(a_matrix.size());
    solveSLAE(a_matrix_backup, right_part_backup, slae_solution);

    double previous_functional = 0.0;
    double current_functional = 0.0;

    if (use_alpha) {
        iterateAlpha(a_matrix_backup, right_part_backup, slae_solution,
                     previous_functional, current_functional);
    } else {
        alpha = 0.0;
        current_functional = previous_functional =
            calculateFunctional(slae_solution);
    }

    std::vector<std::vector<double>> a_alpha_matrix_backup(a_matrix);

    alpha /= alpha_step;

#pragma unroll 4
    for (std::size_t i = 0; i < a_matrix.size(); i++) {
        a_alpha_matrix_backup[i][i] += alpha;
    }

    gamma.resize(finite_elements_count,
                 Point(gamma_start, gamma_start, gamma_start));

    a_matrix_backup = a_alpha_matrix_backup;
    right_part_backup = right_part;
    solveSLAE(a_matrix_backup, right_part_backup, slae_solution);

    current_functional = previous_functional =
        calculateFunctional(slae_solution);

    std::size_t gamma_iteration = 0;

    if (use_gamma) {
        bool is_changed = true;

#pragma unroll 4
        while ((fabs(log10(previous_functional) - log10(current_functional)) <=
                    gamma_coefficient ||
                current_functional <= previous_functional) &&
               is_changed) {
            is_changed = false;

            a_matrix_backup = a_alpha_matrix_backup;

            right_part_backup = right_part;

            addGammaIncludes(a_matrix_backup);

            solveSLAE(a_matrix_backup, right_part_backup, slae_solution);
            current_functional = calculateFunctional(slae_solution);

            calculateNewGamma(is_changed);
        }
    }

    std::cout << "\ngamma_iterations: " << gamma_iteration << '\n';
    std::cout << "\nfunctional = " << calculateFunctional(slae_solution)
              << '\n';
    std::cout << "functional_alpha_gamma = "
              << calculateFunctionalAlphaGamma(slae_solution) << '\n';

#pragma unroll 4
    for (auto& cube : area.finite_elements) {
        cube.vector_of_magnetization =
            Point(slae_solution[3 * cube.finite_elements_count],
                  slae_solution[(3 * cube.finite_elements_count) + 1],
                  slae_solution[(3 * cube.finite_elements_count) + 2]);
    }

    outputResults(slae_solution, i);
}