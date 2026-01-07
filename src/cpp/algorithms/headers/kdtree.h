#include <array>
#include <queue>
#include <memory>
#include <cmath>
#include <limits>

template<size_t K>
class KDTree {
private:
    struct Node {
        std::array<double, K> point;
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
        int embed_index;

        Node(const std::array<double, K>& point, int embed_index)
            : point(point), embed_index(embed_index), left(nullptr), right(nullptr) {}
    };

    std::unique_ptr<Node> root_;

    std::unique_ptr<Node> insert(std::unique_ptr<Node> node, const std::array<double, K>& point, int depth, int embed_index) {
        if (!node) {
            return std::make_unique<Node>(point, embed_index);
        }
        int current_dim = depth % K;
        if (point[current_dim] < node->point[current_dim])
            node->left = insert(std::move(node->left), point, depth + 1, embed_index);
        else
            node->right = insert(std::move(node->right), point, depth + 1, embed_index);

        return node;
    }

    bool search(const Node* node, const std::array<double, K>& point, int depth) const {
        if (node == nullptr) return false;

        if (node->point == point) return true;

        int current_dim = depth % K;

        if (point[current_dim] < node->point[current_dim])
            return search(node->left.get(), point, depth + 1);
        else
            return search(node->right.get(), point, depth + 1);
    }

    double distance(const std::array<double, K>& a, const std::array<double, K>& b) const {
        double sum = 0.0;
        for (size_t i = 0; i < K; i++) {
            double diff = a[i] - b[i];
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    void get_1nn_impl(const Node* node, const std::array<double, K>& query, int depth, int& best_embed_index, double& best_distance) const {
        if (!node) {
            return;
        }

        double dist = distance(query, node->point);

        if (dist < best_distance) {
            best_distance = dist;
            best_embed_index = node->embed_index;
        }

        int current_dim = depth % K;
        double diff = query[current_dim] - node->point[current_dim];

        const Node* near_side = diff < 0 ? node->left.get() : node->right.get();
        const Node* far_side = diff < 0 ? node->right.get() : node->left.get();

        get_1nn_impl(near_side, query, depth + 1, best_embed_index, best_distance);

        if (diff * diff < best_distance) {
            get_1nn_impl(far_side, query, depth + 1, best_embed_index, best_distance);
        }
    }

    void get_knn_impl(const Node* node, const std::array<double, K>& query, int depth, int k, std::priority_queue<std::pair<double, int>>& heap) const {
        if (!node) {
            return;
        }

        double dist = distance(query, node->point);

        if (heap.size() < (size_t)k) {
            heap.push({dist, node->embed_index});
        } else if (dist < heap.top().first) {
            heap.pop();
            heap.push({dist, node->embed_index});
        }

        int current_dim = depth % K;
        double diff = query[current_dim] - node->point[current_dim];

        const Node* near_side = diff < 0 ? node->left.get() : node->right.get();
        const Node* far_side = diff < 0 ? node->right.get() : node->left.get();

        get_knn_impl(near_side, query, depth + 1, k, heap);

        double max_dist = heap.size() >= (size_t)k ? heap.top().first : std::numeric_limits<double>::max();
        if (diff * diff < max_dist) {
            get_knn_impl(far_side, query, depth + 1, k, heap);
        }
    }

public:
    KDTree() : root_(nullptr) {}

    void insert(const std::array<double, K>& point, int embed_index) {
        root_ = insert(std::move(root_), point, 0, embed_index);
    }

    bool search(const std::array<double, K>& point) const {
        return search(root_.get(), point, 0);
    }

    std::pair<int, double> get_1nn(const std::array<double, K>& query) const {
        int best_embed_index = -1;
        double best_distance = std::numeric_limits<double>::max();

        get_1nn_impl(root_.get(), query, 0, best_embed_index, best_distance);

        return {best_embed_index, best_distance};
    }
    std::vector<std::pair<int, double>> get_knn(const std::array<double, K>& query, int k) const {
        std::priority_queue<std::pair<double, int>> heap;
        get_knn_impl(root_.get(), query, 0, k, heap);

        std::vector<std::pair<int, double>> results;
        while (!heap.empty()) {
            auto [dist, idx] = heap.top();
            results.push_back({idx, dist});
            heap.pop();
        }
        std::reverse(results.begin(), results.end());
        return results;
    }
};