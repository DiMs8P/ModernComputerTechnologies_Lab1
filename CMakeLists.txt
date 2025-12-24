cmake_minimum_required(VERSION 3.17)

project(ModernComputerTechnologies_Lab1)

add_executable(my_app src/main.cpp src/directProblem.cpp src/inverseProblem.cpp)
set(CMAKE_CXX_STANDARD 17)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

