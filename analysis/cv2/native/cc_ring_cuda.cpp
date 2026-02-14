#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/imgproc.hpp>

namespace py = pybind11;

namespace {

struct ComponentStat {
    int area = 0;
    int left = 0;
    int top = 0;
    int right = -1;
    int bottom = -1;
};

py::array_t<uint8_t> mat_to_u8_array(const cv::Mat& mat) {
    py::array_t<uint8_t> out({mat.rows, mat.cols});
    auto out_buf = out.request();
    auto* dst = static_cast<uint8_t*>(out_buf.ptr);
    for (int y = 0; y < mat.rows; ++y) {
        const auto* src_row = mat.ptr<uint8_t>(y);
        std::copy(src_row, src_row + mat.cols, dst + static_cast<size_t>(y) * static_cast<size_t>(mat.cols));
    }
    return out;
}

void mark_label_region(
    const cv::Mat& labels,
    int label,
    const ComponentStat& stat,
    cv::Mat& target,
    uint8_t value
) {
    for (int y = stat.top; y <= stat.bottom; ++y) {
        const int* row = labels.ptr<int>(y);
        uint8_t* out_row = target.ptr<uint8_t>(y);
        for (int x = stat.left; x <= stat.right; ++x) {
            if (row[x] == label) {
                out_row[x] = value;
            }
        }
    }
}

cv::Mat make_component_mask_roi(const cv::Mat& labels, int label, const ComponentStat& stat) {
    const int h = stat.bottom - stat.top + 1;
    const int w = stat.right - stat.left + 1;
    cv::Mat comp = cv::Mat::zeros(h, w, CV_8UC1);
    for (int y = stat.top; y <= stat.bottom; ++y) {
        const int* row = labels.ptr<int>(y);
        uint8_t* comp_row = comp.ptr<uint8_t>(y - stat.top);
        for (int x = stat.left; x <= stat.right; ++x) {
            if (row[x] == label) {
                comp_row[x - stat.left] = 255;
            }
        }
    }
    return comp;
}

bool component_has_hole(const cv::Mat& component_u8, int min_hole_area) {
    std::vector<std::vector<cv::Point>> contours;
    cv::Mat hierarchy;
    cv::findContours(component_u8, contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
    if (hierarchy.empty() || contours.empty()) {
        return false;
    }
    const cv::Vec4i* h = hierarchy.ptr<cv::Vec4i>(0);
    for (size_t i = 0; i < contours.size(); ++i) {
        const int parent = h[i][3];
        if (parent >= 0) {
            const double hole_area = std::abs(cv::contourArea(contours[i]));
            if (hole_area >= static_cast<double>(min_hole_area)) {
                return true;
            }
        }
    }
    return false;
}

std::tuple<cv::Mat, bool> connected_components_labels(const cv::Mat& mask_bin) {
    cv::Mat labels;
    bool used_cuda = false;
    try {
        if (cv::cuda::getCudaEnabledDeviceCount() > 0) {
            cv::cuda::GpuMat d_mask;
            cv::cuda::GpuMat d_labels;
            d_mask.upload(mask_bin);
            cv::cuda::connectedComponents(d_mask, d_labels, 8, CV_32S, cv::cuda::CCL_BKE);
            d_labels.download(labels);
            used_cuda = true;
        } else {
            cv::connectedComponents(mask_bin, labels, 8, CV_32S);
        }
    } catch (...) {
        cv::connectedComponents(mask_bin, labels, 8, CV_32S);
        used_cuda = false;
    }
    return {labels, used_cuda};
}

py::tuple filter_by_ring_components_cuda(
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> mask_in,
    const std::string& mode,
    int min_area,
    int min_hole_area
) {
    const auto in_buf = mask_in.request();
    if (in_buf.ndim != 2) {
        throw std::runtime_error("mask must be a 2D uint8 array");
    }
    const int rows = static_cast<int>(in_buf.shape[0]);
    const int cols = static_cast<int>(in_buf.shape[1]);
    cv::Mat mask(rows, cols, CV_8UC1, in_buf.ptr);
    cv::Mat mask_bin;
    cv::compare(mask, 0, mask_bin, cv::CMP_GT);

    auto [labels, used_cuda] = connected_components_labels(mask_bin);
    if (labels.empty()) {
        throw std::runtime_error("connectedComponents failed");
    }

    double max_label_f = 0.0;
    cv::minMaxLoc(labels, nullptr, &max_label_f, nullptr, nullptr);
    const int n_labels = static_cast<int>(max_label_f) + 1;
    std::vector<ComponentStat> stats(static_cast<size_t>(std::max(n_labels, 1)));
    for (auto& s : stats) {
        s.left = cols;
        s.top = rows;
    }

    for (int y = 0; y < rows; ++y) {
        const int* row = labels.ptr<int>(y);
        for (int x = 0; x < cols; ++x) {
            const int label = row[x];
            if (label <= 0 || label >= n_labels) {
                continue;
            }
            auto& s = stats[static_cast<size_t>(label)];
            s.area += 1;
            s.left = std::min(s.left, x);
            s.top = std::min(s.top, y);
            s.right = std::max(s.right, x);
            s.bottom = std::max(s.bottom, y);
        }
    }

    const bool keep_only_rings = (mode == "remove-non-rings");
    cv::Mat out = keep_only_rings ? cv::Mat::zeros(rows, cols, CV_8UC1) : mask_bin.clone();
    cv::Mat removed = cv::Mat::zeros(rows, cols, CV_8UC1);
    int removed_components = 0;
    const int area_thr = std::max(min_area, 1);
    const int hole_thr = std::max(min_hole_area, 1);

    for (int label = 1; label < n_labels; ++label) {
        const auto& s = stats[static_cast<size_t>(label)];
        if (s.area <= 0 || s.right < s.left || s.bottom < s.top) {
            continue;
        }
        if (s.area < area_thr) {
            if (keep_only_rings) {
                mark_label_region(labels, label, s, removed, 255);
                removed_components += 1;
            }
            continue;
        }
        cv::Mat comp_roi = make_component_mask_roi(labels, label, s);
        const bool is_ring = component_has_hole(comp_roi, hole_thr);
        const bool should_remove = keep_only_rings ? (!is_ring) : is_ring;
        if (should_remove) {
            mark_label_region(labels, label, s, out, 0);
            mark_label_region(labels, label, s, removed, 255);
            removed_components += 1;
        } else if (keep_only_rings) {
            mark_label_region(labels, label, s, out, 255);
        }
    }

    return py::make_tuple(
        mat_to_u8_array(out),
        mat_to_u8_array(removed),
        removed_components,
        used_cuda
    );
}

}  // namespace

PYBIND11_MODULE(_cc_ring_cuda, m) {
    m.doc() = "CUDA-assisted ring component filtering using pybind11";
    m.def(
        "filter_by_ring_components_cuda",
        &filter_by_ring_components_cuda,
        py::arg("mask"),
        py::arg("mode"),
        py::arg("min_area"),
        py::arg("min_hole_area")
    );
}
