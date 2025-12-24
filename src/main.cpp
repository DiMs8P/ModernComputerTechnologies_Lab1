#include <filesystem>
#include <sstream>
#include <string>

#include "../include/inverseProblem.h"

int main() {
    int count_dataset_files = 945;
    std::filesystem::path dir = "./dataset/areas";

    for (int i = 1; i <= count_dataset_files; i++) {
        std::ostringstream ss;
        ss << "area_" << std::setw(4) << std::setfill('0') << i << ".txt";
        std::filesystem::path p = dir / ss.str();

        std::string area_input_file_name = p;
        const std::string receivers_input_file_name =
            "./data/input/receivers.txt";
        const std::string config_input_file_name = "./data/input/config.txt";

        MagneticProblem magnetic_problem;

        magnetic_problem.generateData(std::make_tuple(area_input_file_name,
                                                      receivers_input_file_name,
                                                      config_input_file_name), i);

        magnetic_problem.solveMagneticProblem(i);
    }

    return 0;
}