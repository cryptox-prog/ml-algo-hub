#include <filesystem>
#include <iostream>

#include "matrix.hpp"
#include "decesion_tree.hpp"

int main() {
    std::filesystem::path cwd = std::filesystem::current_path();
    std::filesystem::path filename = cwd / "datasets/breast_cancer.csv";

    matrix data(filename);

    matrix train_x, train_y, test_x, test_y;
    matrix::split_dataset(data, train_x, train_y, test_x, test_y);

    train_x.normalize();
    test_x.normalize();

    DecesionTree model;
    model.build_tree(train_x, train_y);

    matrix y_train_pred = model.predict(train_x);
    matrix y_test_pred  = model.predict(test_x);

    DecesionTree::metrics train_score = DecesionTree::get_metrics(y_train_pred, train_y);

    DecesionTree::metrics test_score = DecesionTree::get_metrics(y_test_pred, test_y);

    std::cout << "Training metrics:\n";
    train_score.display(std::cout);

    std::cout << "\nTest metrics:\n";
    test_score.display(std::cout);
}
