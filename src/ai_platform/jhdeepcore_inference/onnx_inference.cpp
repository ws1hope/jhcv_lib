#include "jhdeepcore_inference/onnx_inference.h"
#include <cstring>
#include <iostream>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

namespace JHDeepCore {
namespace inference {

static auto to_model_path(const std::string &s) {
#ifdef _WIN32
    std::wstring ws;
    if (!s.empty()) {
        int sz = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
        if (sz > 0) {
            ws.resize(sz - 1);
            MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &ws[0], sz);
        } else {
            ws = std::wstring(s.begin(), s.end());
        }
    }
    return ws;
#else
    return s;
#endif
}

OnnxInference::OnnxInference(const std::string &model_path, const std::string &device,
                             const std::vector<std::string> &class_names, bool warmup)
    : BaseInference(model_path, device, class_names)
#ifdef ONNXRUNTIME_FOUND
      ,
      env_(ORT_LOGGING_LEVEL_WARNING, "JHDeepCore"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
#endif
      ,
      model_loaded_(false), warmup_enabled_(warmup) {
#ifdef ONNXRUNTIME_FOUND
    session_options_.SetIntraOpNumThreads(8);
    session_options_.SetInterOpNumThreads(8);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    session_options_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);

    session_options_.AddConfigEntry("session.enable_mem_pattern", "0");
    session_options_.AddConfigEntry("session.enable_mem_reuse", "1");

    if (device_ == "cuda") {
#ifdef USE_CUDA
        try {
            OrtCUDAProviderOptions cuda_options;
            cuda_options.device_id = 0;
            session_options_.AppendExecutionProvider_CUDA(cuda_options);
            std::cout << "[INFO] ONNX Runtime: using CUDA provider" << std::endl;
        } catch (const std::exception &e) {
            std::cerr << "[WARN] CUDA provider not available, falling back to CPU: " << e.what() << std::endl;
            device_ = "cpu";
        }
#else
        std::cerr << "[WARN] CUDA not compiled in, using optimized CPU for Mac M-series" << std::endl;
        device_ = "cpu";
#endif
    } else if (device_ == "cpu") {
        std::cout << "[INFO] ONNX Runtime: using optimized CPU for Mac M-series chips" << std::endl;
    }
#endif
}

OnnxInference::~OnnxInference() {
#ifdef ONNXRUNTIME_FOUND
    session_.reset();
#endif
}

bool OnnxInference::LoadModel() {
#ifdef ONNXRUNTIME_FOUND
    try {
        auto model_path = to_model_path(model_path_);
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);

        Ort::AllocatorWithDefaultOptions allocator;

        size_t num_input_nodes = session_->GetInputCount();
        if (num_input_nodes > 0) {
            auto input_name_allocated = session_->GetInputNameAllocated(0, allocator);
            input_name_ = std::string(input_name_allocated.get());

            Ort::TypeInfo input_type_info = session_->GetInputTypeInfo(0);
            auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
            input_shape_ = input_tensor_info.GetShape();

            // 动态尺寸模型（-1 3 -1 -1）从 YAML 配置解析 H/W
            if (input_shape_.size() >= 4) {
                cv::Size target = config_.img_scale.width > 0 ? config_.img_scale : cv::Size(640, 640);
                if (input_shape_[0] == -1) input_shape_[0] = 1;
                if (input_shape_[2] == -1) input_shape_[2] = target.height;
                if (input_shape_[3] == -1) input_shape_[3] = target.width;
            }
        }

        size_t num_output_nodes = session_->GetOutputCount();
        output_names_.clear();
        output_shapes_.clear();
        for (size_t i = 0; i < num_output_nodes; ++i) {
            auto output_name_allocated = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(std::string(output_name_allocated.get()));

            Ort::TypeInfo output_type_info = session_->GetOutputTypeInfo(i);
            auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
            output_shapes_.push_back(output_tensor_info.GetShape());
        }

        // 预分配推理输入缓冲区
        size_t input_size = 1;
        for (int64_t dim : input_shape_) {
            input_size *= static_cast<size_t>(dim);
        }
        input_buffer_.resize(input_size);

        // 预构建 C 字符串指针（推理时不再重复构建）
        output_names_cstr_.clear();
        for (const auto &name : output_names_) {
            output_names_cstr_.push_back(name.c_str());
        }
        input_names_cstr_ = {input_name_.c_str()};

        model_loaded_ = true;

        if (warmup_enabled_ && device_ == "cuda") {
            WarmupModel();
        }

        return true;
    } catch (const std::exception &e) {
        std::cerr << "Error: Failed to load ONNX model: " << e.what() << std::endl;
        model_loaded_ = false;
        return false;
    }
#else
    std::cerr << "Error: ONNX Runtime not found" << std::endl;
    return false;
#endif
}

ClassificationResult OnnxInference::InferSingle(const cv::Mat &image) {
    if (!model_loaded_) {
        throw std::runtime_error("Model not loaded, call LoadModel() first");
    }

    cv::Mat preprocessed = PreprocessImageCommon(image);
    PreprocessForOnnx(preprocessed);

    std::vector<float> output = RunInference(input_buffer_);

    return ProcessClassificationOutput(output);
}

std::vector<ClassificationResult> OnnxInference::InferBatch(const std::vector<cv::Mat> &images) {
    std::vector<ClassificationResult> results;
    for (const auto &image : images) {
        results.push_back(InferSingle(image));
    }
    return results;
}

SegmentationResult OnnxInference::InferSingleSegmentation(const cv::Mat &image) {
    std::vector<int64_t> shape;
    auto scores = RunSegmentation(image, shape);
    return ProcessSegmentationOutput(scores, shape);
}

cv::Mat OnnxInference::InferBinarySegmentationMask(const cv::Mat &image) {
#ifdef ONNXRUNTIME_FOUND
    if (model_loaded_ && (input_shape_.size() != 4 || input_shape_[0] != 1 || input_shape_[1] != 3)) {
        throw std::runtime_error("Binary segmentation requires a [1, 3, H, W] input");
    }
#endif
    std::vector<int64_t> shape;
    auto scores = RunSegmentation(image, shape);
    if (shape.size() != 4 || shape[0] != 1 || shape[1] != 2 ||
        shape[2] <= 0 || shape[3] <= 0) {
        throw std::runtime_error("Binary segmentation requires a [1, 2, H, W] output");
    }
    const auto height = static_cast<int>(shape[2]);
    const auto width = static_cast<int>(shape[3]);
    cv::Mat background(height, width, CV_32F, scores.data());
    cv::Mat foreground(height, width, CV_32F, scores.data() + background.total());
    if (!cv::checkRange(background) || !cv::checkRange(foreground)) {
        throw std::runtime_error("Binary segmentation returned non-finite scores");
    }
    cv::Mat difference = foreground - background;
    if (difference.size() != image.size()) {
        cv::Mat resized;
        cv::resize(difference, resized, image.size(), 0, 0, cv::INTER_LINEAR);
        difference = std::move(resized);
    }
    cv::Mat mask;
    cv::compare(difference, 0.0, mask, cv::CMP_GT);
    return mask;
}

std::vector<float> OnnxInference::RunSegmentation(const cv::Mat &image, std::vector<int64_t> &shape) {
    if (!model_loaded_) {
        throw std::runtime_error("Model not loaded, call LoadModel() first");
    }

    cv::Mat preprocessed = PreprocessImageCommon(image);
    PreprocessForOnnx(preprocessed);

#ifdef ONNXRUNTIME_FOUND
    if (!session_) {
        throw std::runtime_error("Model session not initialized");
    }

    Ort::Value input_tensor =
        Ort::Value::CreateTensor<float>(memory_info_, input_buffer_.data(), input_buffer_.size(),
                                        input_shape_.data(), input_shape_.size());

    auto output_tensors = session_->Run(Ort::RunOptions{nullptr}, input_names_cstr_.data(), &input_tensor, 1,
                                        output_names_cstr_.data(), output_names_cstr_.size());

    if (output_tensors.empty()) {
        throw std::runtime_error("Inference output is empty");
    }

    auto tensor_info = output_tensors.front().GetTensorTypeAndShapeInfo();
    if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("Segmentation requires float output scores");
    }
    const float *float_array = output_tensors.front().GetTensorData<float>();
    size_t output_size = tensor_info.GetElementCount();
    shape = tensor_info.GetShape();
    return std::vector<float>(float_array, float_array + output_size);
#else
    throw std::runtime_error("ONNX Runtime not found");
#endif

}

std::vector<SegmentationResult> OnnxInference::InferBatchSegmentation(const std::vector<cv::Mat> &images) {
    std::vector<SegmentationResult> results;
    for (const auto &image : images) {
        results.push_back(InferSingleSegmentation(image));
    }
    return results;
}

DetectionResult OnnxInference::InferSingleDetection(const cv::Mat &image) {
    if (!model_loaded_) {
        throw std::runtime_error("Model not loaded, call LoadModel() first");
    }

    cv::Mat preprocessed = PreprocessImageDetection(image);
    PreprocessForOnnx(preprocessed);

#ifdef ONNXRUNTIME_FOUND
    if (!session_) {
        throw std::runtime_error("Model session not initialized");
    }

    Ort::Value input_tensor =
        Ort::Value::CreateTensor<float>(memory_info_, input_buffer_.data(), input_buffer_.size(),
                                        input_shape_.data(), input_shape_.size());

    auto output_tensors = session_->Run(Ort::RunOptions{nullptr}, input_names_cstr_.data(), &input_tensor, 1,
                                        output_names_cstr_.data(), output_names_cstr_.size());

    if (output_tensors.empty()) {
        throw std::runtime_error("Inference output is empty");
    }

    float *float_array = output_tensors.front().GetTensorMutableData<float>();
    auto tensor_info = output_tensors.front().GetTensorTypeAndShapeInfo();
    size_t output_size = tensor_info.GetElementCount();
    std::vector<int64_t> output_shape = tensor_info.GetShape();
    std::vector<float> output(float_array, float_array + output_size);
#else
    throw std::runtime_error("ONNX Runtime not found");
#endif

    return ProcessDetectionOutput(output, output_shape);
}

std::vector<DetectionResult> OnnxInference::InferBatchDetection(const std::vector<cv::Mat> &images) {
    std::vector<DetectionResult> results;
    for (const auto &image : images) {
        results.push_back(InferSingleDetection(image));
    }
    return results;
}

InstanceSegmentationResult OnnxInference::InferSingleInstanceSegmentation(const cv::Mat &image) {
    if (!model_loaded_) {
        throw std::runtime_error("Model not loaded, call LoadModel() first");
    }

    cv::Mat preprocessed = PreprocessImageDetection(image);
    PreprocessForOnnx(preprocessed);

#ifdef ONNXRUNTIME_FOUND
    if (!session_) {
        throw std::runtime_error("Model session not initialized");
    }

    Ort::Value input_tensor =
        Ort::Value::CreateTensor<float>(memory_info_, input_buffer_.data(), input_buffer_.size(),
                                        input_shape_.data(), input_shape_.size());

    auto output_tensors = session_->Run(Ort::RunOptions{nullptr}, input_names_cstr_.data(), &input_tensor, 1,
                                        output_names_cstr_.data(), output_names_cstr_.size());

    if (output_tensors.empty() || output_tensors.size() < 2) {
        throw std::runtime_error("Instance segmentation model should have two outputs");
    }

    float *detection_array = output_tensors[0].GetTensorMutableData<float>();
    auto detection_tensor_info = output_tensors[0].GetTensorTypeAndShapeInfo();
    size_t detection_size = detection_tensor_info.GetElementCount();
    std::vector<int64_t> detection_output_shape = detection_tensor_info.GetShape();
    std::vector<float> detection_output(detection_array, detection_array + detection_size);

    float *protos_array = output_tensors[1].GetTensorMutableData<float>();
    auto protos_tensor_info = output_tensors[1].GetTensorTypeAndShapeInfo();
    size_t protos_size = protos_tensor_info.GetElementCount();
    std::vector<int64_t> protos_output_shape = protos_tensor_info.GetShape();
    std::vector<float> protos_output(protos_array, protos_array + protos_size);

#else
    throw std::runtime_error("ONNX Runtime not found");
#endif

    return ProcessInstanceSegmentationOutput(detection_output, detection_output_shape, protos_output,
                                             protos_output_shape);
}

std::vector<InstanceSegmentationResult> OnnxInference::InferBatchInstanceSegmentation(
    const std::vector<cv::Mat> &images) {
    std::vector<InstanceSegmentationResult> results;
    for (const auto &image : images) {
        results.push_back(InferSingleInstanceSegmentation(image));
    }
    return results;
}

void OnnxInference::WarmupModel(int iterations) {
#ifdef ONNXRUNTIME_FOUND
    if (!model_loaded_) {
        return;
    }

    try {
        std::fill(input_buffer_.begin(), input_buffer_.end(), 0.0f);
        for (int i = 0; i < iterations; ++i) {
            RunInference(input_buffer_);
        }
    } catch (const std::exception &e) {
        std::cerr << "Warning: GPU warmup failed: " << e.what() << std::endl;
    }
#endif
}

void OnnxInference::PreprocessForOnnx(const cv::Mat &image) {
    const cv::Mat *img = &image;
    cv::Mat resized;
    if (input_shape_.size() >= 4) {
        int expected_h = static_cast<int>(input_shape_[2]);
        int expected_w = static_cast<int>(input_shape_[3]);
        if (image.rows != expected_h || image.cols != expected_w) {
            cv::resize(image, resized, cv::Size(expected_w, expected_h));
            img = &resized;
        }
    }

    int channels = img->channels();
    int height = img->rows;
    int width = img->cols;
    size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);

    // HWC -> NCHW：split 按通道拆成连续平面（内部 SIMD），再逐通道 memcpy 拼回 flat buffer，
    // 取代逐像素标量散写（数值逐位一致）
    std::vector<cv::Mat> ch;
    cv::split(*img, ch);
    float *dst = input_buffer_.data();
    for (int k = 0; k < channels; ++k) {
        memcpy(dst + k * hw, ch[k].ptr<float>(), hw * sizeof(float));
    }
}

std::vector<float> OnnxInference::RunInference(const std::vector<float> &input_data) {
#ifdef ONNXRUNTIME_FOUND
    if (!model_loaded_ || !session_) {
        throw std::runtime_error("Model not loaded");
    }

    Ort::Value input_tensor =
        Ort::Value::CreateTensor<float>(memory_info_, const_cast<float *>(input_data.data()), input_data.size(),
                                        input_shape_.data(), input_shape_.size());

    auto output_tensors = session_->Run(Ort::RunOptions{nullptr}, input_names_cstr_.data(), &input_tensor, 1,
                                        output_names_cstr_.data(), output_names_cstr_.size());

    if (output_tensors.empty()) {
        throw std::runtime_error("Inference output is empty");
    }

    float *float_array = output_tensors.front().GetTensorMutableData<float>();
    auto tensor_info = output_tensors.front().GetTensorTypeAndShapeInfo();
    size_t output_size = tensor_info.GetElementCount();

    std::vector<float> output(float_array, float_array + output_size);
    return output;
#else
    throw std::runtime_error("ONNX Runtime not found");
#endif
}

} // namespace inference
} // namespace JHDeepCore
