#ifndef INVERSE_H
#define INVERSE_H

#include <iostream>
#include <string>
#include <tuple>
#include <vector>
#include <fstream>
#include <cmath>

#include "directProblem.h"

class MagneticProblem {
public: 
    void inputReceiversData(const std::string& input_receivers_data_file_name, int i);

    void inputProblemConfiguration(const std::string& input_configuration_data_file_name);

    void outputResults(const std::vector<double>& slae_solution, int i);

    void outputSolution(const std::vector<double>& solution,
                        const std::string& filename);

    static void normalizeSLAERow(std::vector<std::vector<double>>& matrix,
                                 std::vector<double>& right_part,
                                 std::size_t row);

    static void solveSLAE(std::vector<std::vector<double>>& matrix,
                          std::vector<double>& right_part,
                          std::vector<double>& solution);

    void generateData(std::tuple<std::string, std::string, std::string> file_names, int i);

    bool use_alpha = true;
    bool use_gamma = true;

    double alpha_start = 1e-15;
    double alpha_step = 2.0;
    double alpha_coefficient = 10.0;

    double gamma_start = 1e-15;
    double gamma_step = 2.0;
    double gamma_coefficient = 3.0;
    double gamma_difference = 1e-5;

    double alpha = 0.0;

    std::vector<Point> gamma;

    std::size_t finite_elements_count = 0;
    std::size_t receivers_count = 0;

    std::vector<std::vector<double>> a_matrix;
    std::vector<double> right_part;
    std::vector<std::vector<Point>> l_matrix;
    std::vector<std::pair<Point, Point>> receivers;

    Area area;

    void makeLMatrix();
    void makeAMatrix();
    void makeBVector();

    double calculateFunctional(const std::vector<double>& solution);

    void iterateAlpha(std::vector<std::vector<double>>& a_matrix_backup,
                      std::vector<double>& right_part_backup,
                      std::vector<double>& slae_solution,
                      double& previous_functional, 
                      double& current_functional);

    void addGammaIncludes(std::vector<std::vector<double>>& a_matrix_backup);

    void calculateNewGamma(bool& is_changed);

    double calculateFunctionalAlphaGamma(const std::vector<double>& solution);

    void solveMagneticProblem(int i);
};

#endif