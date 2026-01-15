#pragma once

#include <array>
#include <vector>
#include <queue>
#include <memory>
#include <cmath>
#include <limits>
#include <algorithm>

template<size_t K>
struct DataPoint {
    std::array<double, K> features;
    int id;
};

template<size_t K>
class BallTree {
private:
    struct Node {
        std::array<double, K> center;
        double radius;
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
        std::vector<DataPoint<K>> points;
        bool is_leaf;

        Node() : radius(0), is_leaf(false) {}
    };

    std::unique_ptr<Node> root_;
    size_t leaf_size_ = 20;

    double distance_sq(const std::array<double, K>& a, const std::array<double, K>& b) const {
        double sum = 0.0;
        for (size_t i = 0; i < K; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }

    double distance(const std::array<double, K>& a, const std::array<double, K>& b) const {
        return std::sqrt(distance_sq(a, b));
    }

    std::unique_ptr<Node> build(std::vector<DataPoint<K>>& data) {
        auto node = std::make_unique<Node>();

        std::array<double, K> centroid = {0};
        for (const auto& p : data) {
            for (size_t i = 0; i < K; i++) centroid[i] += p.features[i];
        }
        for (size_t i = 0; i < K; i++) centroid[i] /= data.size();
        node->center = centroid;

        double max_dist_sq = 0;
        int farthest_idx = 0;
        for (size_t i = 0; i < data.size(); i++) {
            double d = distance_sq(centroid, data[i].features);
            if (d > max_dist_sq) {
                max_dist_sq = d;
                farthest_idx = i;
            }
        }
        node->radius = std::sqrt(max_dist_sq);

        if (data.size() <= leaf_size_) {
            node->is_leaf = true;
            node->points = std::move(data);
            return node;
        }

        DataPoint<K> pivot_A = data[farthest_idx];

        DataPoint<K> pivot_B = data[0];
        double max_d_ab = -1;
        for(const auto& p : data) {
            double d = distance_sq(pivot_A.features, p.features);
            if(d > max_d_ab) {
                max_d_ab = d;
                pivot_B = p;
            }
        }

        std::vector<DataPoint<K>> left_data, right_data;
        for(const auto& p : data) {
            if(distance_sq(p.features, pivot_A.features) < distance_sq(p.features, pivot_B.features))
                left_data.push_back(p);
            else
                right_data.push_back(p);
        }

        if(left_data.empty() || right_data.empty()) {
             node->is_leaf = true;
             node->points = std::move(data);
             return node;
        }

        node->left = build(left_data);
        node->right = build(right_data);

        return node;
    }

    void get_knn_impl(const Node* node, const std::array<double, K>& query, int k,
                      std::priority_queue<std::pair<double, int>>& heap) const {
        if (!node) return;

        double dist_to_center = distance(query, node->center);
        double dist_to_ball = dist_to_center - node->radius;

        if (heap.size() == (size_t)k && dist_to_ball >= heap.top().first) {
            return;
        }

        if (node->is_leaf) {
            for (const auto& p : node->points) {
                double d = distance(query, p.features);
                if (heap.size() < (size_t)k) {
                    heap.push({d, p.id});
                } else if (d < heap.top().first) {
                    heap.pop();
                    heap.push({d, p.id});
                }
            }
        } else {
            double d_left = distance(query, node->left->center);
            double d_right = distance(query, node->right->center);

            if (d_left < d_right) {
                get_knn_impl(node->left.get(), query, k, heap);
                get_knn_impl(node->right.get(), query, k, heap);
            } else {
                get_knn_impl(node->right.get(), query, k, heap);
                get_knn_impl(node->left.get(), query, k, heap);
            }
        }
    }

    void get_1nn_impl(const Node* node, const std::array<double, K>& query,
                      int& best_index, double& best_dist) const {
        if (!node) return;

        double dist_to_center = distance(query, node->center);

        if (dist_to_center - node->radius >= best_dist) {
            return;
        }

        if (node->is_leaf) {
            for (const auto& p : node->points) {
                double d = distance(query, p.features);
                if (d < best_dist) {
                    best_dist = d;
                    best_index = p.id;
                }
            }
        } else {
            double d_left = distance(query, node->left->center);
            double d_right = distance(query, node->right->center);

            if (d_left < d_right) {
                get_1nn_impl(node->left.get(), query, best_index, best_dist);

                if (d_right - node->right->radius < best_dist) {
                    get_1nn_impl(node->right.get(), query, best_index, best_dist);
                }
            } else {
                get_1nn_impl(node->right.get(), query, best_index, best_dist);
                if (d_left - node->left->radius < best_dist) {
                    get_1nn_impl(node->left.get(), query, best_index, best_dist);
                }
            }
        }
    }

public:
    BallTree() : root_(nullptr) {}

    void fit(const std::vector<std::vector<double>>& raw_data, const std::vector<int>& ids) {
        std::vector<DataPoint<K>> data;
        data.reserve(raw_data.size());

        for(size_t i=0; i<raw_data.size(); ++i) {
            DataPoint<K> dp;
            std::copy(raw_data[i].begin(), raw_data[i].end(), dp.features.begin());
            dp.id = ids[i];
            data.push_back(dp);
        }
        root_ = build(data);
    }

    bool search(const std::vector<double>& query_vec) const {
        auto [idx, dist] = get_1nn(query_vec);
        return dist < 1e-9;
    }

    std::vector<std::pair<int, double>> get_knn(const std::vector<double>& query_vec, int k) const {
        if (k <= 0) {
            return {};
        }

        std::array<double, K> query;
        std::copy(query_vec.begin(), query_vec.end(), query.begin());

        std::priority_queue<std::pair<double, int>> heap;
        get_knn_impl(root_.get(), query, k, heap);

        std::vector<std::pair<int, double>> results;
        while (!heap.empty()) {
            results.push_back({heap.top().second, heap.top().first});
            heap.pop();
        }
        std::reverse(results.begin(), results.end());
        return results;
    }

    std::pair<int, double> get_1nn(const std::vector<double>& query_vec) const {
        std::array<double, K> query;
        std::copy(query_vec.begin(), query_vec.end(), query.begin());

        int best_index = -1;
        double best_dist = std::numeric_limits<double>::max();

        get_1nn_impl(root_.get(), query, best_index, best_dist);

        return {best_index, best_dist};
    }
};