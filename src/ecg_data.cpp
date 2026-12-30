/**
 * @file ecg_data.cpp
 * @brief Implementation of ECG CSV loading and stratified splitting.
 */
#include "ecg_data.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ecg {
namespace {

std::string line_error(std::size_t line_number, const std::string& message) {
    return "line " + std::to_string(line_number) + ": " + message;
}

std::string trim(const std::string& text) {
    std::size_t begin = 0;
    while (begin < text.size() && (text[begin] == ' ' || text[begin] == '\t')) ++begin;
    std::size_t end = text.size();
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t')) --end;
    return text.substr(begin, end - begin);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = line.find(',', start);
        std::string field =
            (comma == std::string::npos) ? line.substr(start) : line.substr(start, comma - start);
        if (!field.empty() && field.back() == '\r') field.pop_back();
        fields.push_back(trim(field));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return fields;
}

float parse_finite_float(const std::string& field, std::size_t line_number, const char* what) {
    if (field.empty())
        throw std::runtime_error(line_error(line_number, std::string("empty ") + what));
    char* end = nullptr;
    const float value = std::strtof(field.c_str(), &end);
    if (end == field.c_str() || *end != '\0') {
        throw std::runtime_error(
            line_error(line_number, std::string("invalid ") + what + " '" + field + "'"));
    }
    if (!std::isfinite(value)) {
        throw std::runtime_error(
            line_error(line_number, std::string("non-finite ") + what + " '" + field + "'"));
    }
    return value;
}

std::uint8_t parse_label(const std::string& field, std::size_t line_number,
                         std::size_t class_count) {
    const float value = parse_finite_float(field, line_number, "label");
    const float rounded = std::round(value);
    if (std::fabs(value - rounded) > 1e-6f) {
        throw std::runtime_error(line_error(line_number, "non-integer label '" + field + "'"));
    }
    if (rounded < 0.0f || rounded >= static_cast<float>(class_count)) {
        throw std::runtime_error(line_error(line_number, "label out of range '" + field + "'"));
    }
    return static_cast<std::uint8_t>(rounded);
}

void shuffle_indices(std::vector<std::size_t>& indices, FMatRng& rng) {
    for (std::size_t i = indices.size(); i > 1; --i) {
        const std::size_t j =
            static_cast<std::size_t>(fmat_rng_uniform(&rng) * static_cast<float>(i));
        std::swap(indices[i - 1], indices[j]);
    }
}

}  // namespace

const char* class_name(std::uint8_t label) {
    return label < kClassCount ? kClassNames[label] : "?";
}

Dataset load_dataset_csv(const std::string& path, std::size_t feature_count, LabelPolicy policy) {
    if (feature_count == 0)
        throw std::invalid_argument("load_dataset_csv: feature_count must be positive");
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open CSV file: " + path);

    Dataset data;
    data.feature_count = feature_count;

    std::string line;
    std::size_t line_number = 0;
    bool layout_known = false;
    bool has_labels = false;

    while (std::getline(in, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) throw std::runtime_error(line_error(line_number, "empty row"));

        const std::vector<std::string> fields = split_csv_line(line);
        if (!layout_known) {
            if (policy == LabelPolicy::Required) {
                if (fields.size() != feature_count + 1) {
                    throw std::runtime_error(
                        line_error(line_number, "expected " + std::to_string(feature_count + 1) +
                                                    " fields (features + label), got " +
                                                    std::to_string(fields.size())));
                }
                has_labels = true;
            } else {
                if (fields.size() == feature_count) {
                    has_labels = false;
                } else if (fields.size() == feature_count + 1) {
                    has_labels = true;
                } else {
                    throw std::runtime_error(line_error(
                        line_number, "expected " + std::to_string(feature_count) + " or " +
                                         std::to_string(feature_count + 1) + " fields, got " +
                                         std::to_string(fields.size())));
                }
            }
            layout_known = true;
        } else {
            const std::size_t expected = feature_count + (has_labels ? 1 : 0);
            if (fields.size() != expected) {
                throw std::runtime_error(
                    line_error(line_number, "expected " + std::to_string(expected) +
                                                " fields, got " + std::to_string(fields.size())));
            }
        }

        const std::size_t row = data.rows;
        for (std::size_t c = 0; c < feature_count; ++c) {
            data.features.push_back(parse_finite_float(fields[c], line_number, "feature"));
        }
        if (has_labels) {
            data.labels.push_back(parse_label(fields[feature_count], line_number, kClassCount));
        }
        data.rows = row + 1;
    }

    if (data.rows == 0) throw std::runtime_error("CSV file contains no data rows: " + path);
    data.has_labels = has_labels;
    return data;
}

StratifiedSplit stratified_split(const std::vector<std::uint8_t>& labels,
                                 double validation_fraction, std::uint64_t seed,
                                 std::size_t class_count) {
    if (labels.empty()) throw std::runtime_error("stratified_split: labels are empty");
    if (class_count == 0)
        throw std::runtime_error("stratified_split: class_count must be positive");
    if (!(validation_fraction > 0.0 && validation_fraction < 1.0)) {
        throw std::runtime_error("stratified_split: validation_fraction must be in (0,1)");
    }

    std::vector<std::vector<std::size_t>> by_class(class_count);
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] >= class_count) {
            throw std::runtime_error("stratified_split: invalid label at row " + std::to_string(i));
        }
        by_class[labels[i]].push_back(i);
    }

    FMatRng rng;
    fmat_rng_seed(&rng, seed);
    StratifiedSplit split;
    split.train_indices.reserve(labels.size());
    split.validation_indices.reserve(
        static_cast<std::size_t>(std::ceil(labels.size() * validation_fraction)));

    for (std::size_t c = 0; c < class_count; ++c) {
        std::vector<std::size_t>& indices = by_class[c];
        if (indices.empty()) continue;
        shuffle_indices(indices, rng);
        std::size_t validation_count = static_cast<std::size_t>(
            std::llround(static_cast<double>(indices.size()) * validation_fraction));
        if (indices.size() >= 2) {
            validation_count = std::max<std::size_t>(1, validation_count);
            validation_count = std::min(validation_count, indices.size() - 1);
        } else {
            validation_count = 0;
        }
        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (i < validation_count) {
                split.validation_indices.push_back(indices[i]);
            } else {
                split.train_indices.push_back(indices[i]);
            }
        }
    }
    shuffle_indices(split.train_indices, rng);
    shuffle_indices(split.validation_indices, rng);
    return split;
}

std::vector<std::string> load_group_ids(const std::string& path, std::size_t expected_rows) {
    if (expected_rows == 0)
        throw std::invalid_argument("load_group_ids: expected_rows must be positive");
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open groups file: " + path);

    std::vector<std::string> groups;
    groups.reserve(expected_rows);
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(in, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string id = trim(line);
        if (id.empty()) {
            throw std::runtime_error(line_error(line_number, "empty group id"));
        }
        groups.push_back(std::move(id));
    }
    if (groups.size() != expected_rows) {
        throw std::runtime_error("groups file " + path + ": expected " +
                                 std::to_string(expected_rows) + " group ids, got " +
                                 std::to_string(groups.size()));
    }
    return groups;
}

StratifiedSplit grouped_stratified_split(const std::vector<std::uint8_t>& labels,
                                         const std::vector<std::string>& groups,
                                         double validation_fraction, std::uint64_t seed,
                                         std::size_t class_count) {
    if (labels.empty()) throw std::runtime_error("grouped_stratified_split: labels are empty");
    if (groups.size() != labels.size()) {
        throw std::runtime_error("grouped_stratified_split: groups/labels size mismatch");
    }
    if (class_count == 0) {
        throw std::runtime_error("grouped_stratified_split: class_count must be positive");
    }
    if (!(validation_fraction > 0.0 && validation_fraction < 1.0)) {
        throw std::runtime_error("grouped_stratified_split: validation_fraction must be in (0,1)");
    }

    struct GroupInfo {
        std::string id;
        std::vector<std::size_t> indices;
        std::vector<std::uint64_t> counts;
    };
    std::unordered_map<std::string, std::size_t> lookup;
    std::vector<GroupInfo> group_infos;
    std::vector<std::size_t> row_group(labels.size());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] >= class_count) {
            throw std::runtime_error("grouped_stratified_split: invalid label at row " +
                                     std::to_string(i));
        }
        if (groups[i].empty()) {
            throw std::runtime_error("grouped_stratified_split: empty group id at row " +
                                     std::to_string(i));
        }
        auto found = lookup.find(groups[i]);
        if (found == lookup.end()) {
            const std::size_t group_index = group_infos.size();
            lookup.emplace(groups[i], group_index);
            group_infos.push_back(
                GroupInfo{groups[i], {}, std::vector<std::uint64_t>(class_count, 0)});
            found = lookup.find(groups[i]);
        }
        const std::size_t group_index = found->second;
        row_group[i] = group_index;
        group_infos[group_index].indices.push_back(i);
        group_infos[group_index].counts[labels[i]]++;
    }

    std::vector<double> class_total(class_count, 0.0);
    for (const GroupInfo& group : group_infos) {
        for (std::size_t c = 0; c < class_count; ++c) {
            class_total[c] += static_cast<double>(group.counts[c]);
        }
    }
    std::vector<double> target_validation(class_count, 0.0);
    for (std::size_t c = 0; c < class_count; ++c) {
        target_validation[c] = class_total[c] * validation_fraction;
    }

    const std::size_t group_count = group_infos.size();
    std::vector<std::size_t> order(group_count);
    std::iota(order.begin(), order.end(), 0);
    FMatRng rng;
    fmat_rng_seed(&rng, seed);
    shuffle_indices(order, rng);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return group_infos[a].indices.size() > group_infos[b].indices.size();
    });

    std::vector<bool> in_validation(group_count, false);
    std::vector<double> validation_counts(class_count, 0.0);
    std::size_t validation_groups = 0;
    for (std::size_t group_index : order) {
        if (group_count == 1) break;
        const GroupInfo& group = group_infos[group_index];
        double cost = 0.0;
        for (std::size_t c = 0; c < class_count; ++c) {
            const double current = validation_counts[c] - target_validation[c];
            const double add = static_cast<double>(group.counts[c]);
            cost += (current + add) * (current + add) - current * current;
        }
        if (cost < 0.0) {
            in_validation[group_index] = true;
            ++validation_groups;
            for (std::size_t c = 0; c < class_count; ++c) {
                validation_counts[c] += static_cast<double>(group.counts[c]);
            }
        }
    }
    if (group_count >= 2 && validation_groups == 0) {
        // order is descending by group size, so back() is the smallest group.
        in_validation[order.back()] = true;
        ++validation_groups;
    } else if (group_count >= 2 && validation_groups == group_count) {
        in_validation[order.back()] = false;
        --validation_groups;
    }

    StratifiedSplit split;
    split.train_indices.reserve(labels.size());
    split.validation_indices.reserve(labels.size());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (in_validation[row_group[i]]) {
            split.validation_indices.push_back(i);
        } else {
            split.train_indices.push_back(i);
        }
    }
    shuffle_indices(split.train_indices, rng);
    shuffle_indices(split.validation_indices, rng);
    return split;
}

SubsetMatrices make_subset(const Dataset& data, const std::vector<std::size_t>& indices,
                           std::size_t class_count) {
    if (data.feature_count == 0 || data.rows == 0) {
        throw std::runtime_error("make_subset: invalid dataset");
    }
    if (!data.has_labels || data.labels.size() != data.rows) {
        throw std::runtime_error("make_subset: dataset has no labels");
    }
    if (data.features.size() != data.rows * data.feature_count) {
        throw std::runtime_error("make_subset: inconsistent feature storage");
    }
    if (indices.empty()) throw std::runtime_error("make_subset: empty index set");

    SubsetMatrices out;
    out.x = solidc::Matrix::zeros(indices.size(), data.feature_count);
    out.y = solidc::Matrix::zeros(indices.size(), class_count);
    out.labels.resize(indices.size());
    for (std::size_t r = 0; r < indices.size(); ++r) {
        const std::size_t src_row = indices[r];
        if (src_row >= data.rows) {
            throw std::runtime_error("make_subset: row index out of range");
        }
        const std::uint8_t label = data.labels[src_row];
        if (label >= class_count) {
            throw std::runtime_error("make_subset: label out of range");
        }
        out.labels[r] = label;
        const float* src = data.features.data() + (src_row * data.feature_count);
        for (std::size_t c = 0; c < data.feature_count; ++c) out.x.set(r, c, src[c]);
        out.y.set(r, label, 1.0f);
    }
    return out;
}

}  // namespace ecg
