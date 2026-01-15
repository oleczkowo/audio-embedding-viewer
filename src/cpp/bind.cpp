#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "algorithms/headers/kdtree.h"
#include "algorithms/headers/balltree.h"

namespace py = pybind11;

PYBIND11_MODULE(algorithms_cpp, m) {
    py::class_<KDTree<512>>(m, "KDTree")
        .def(py::init<>())
        .def("insert", [](KDTree<512>& self, const std::vector<double>& point, int embed_index) {
            std::array<double, 512> arr;
            std::copy(point.begin(), point.end(), arr.begin());
            self.insert(arr, embed_index);
        })
        .def("search", [](KDTree<512>& self, const std::vector<double>& point) {
            std::array<double, 512> arr;
            std::copy(point.begin(), point.end(), arr.begin());
            return self.search(arr);
        })
        .def("get_1nn", [](KDTree<512>& self, const std::vector<double>& query) {
            std::array<double, 512> arr;
            std::copy(query.begin(), query.end(), arr.begin());
            return self.get_1nn(arr);
        })
        .def("get_knn", [](KDTree<512>& self, const std::vector<double>& query, int k) {
            std::array<double, 512> arr;
            std::copy(query.begin(), query.end(), arr.begin());
            return self.get_knn(arr, k);
        });

    py::class_<BallTree<512>>(m, "BallTree")
        .def(py::init<>())
        .def("fit", &BallTree<512>::fit, "Build the tree from list of vectors and ids")
        .def("get_knn", &BallTree<512>::get_knn, "Search for k nearest neighbors")
        .def("get_1nn", &BallTree<512>::get_1nn, "Search for the single nearest neighbor")
        .def("search", &BallTree<512>::search, "Check if vector exists (duplicate check)");
}
