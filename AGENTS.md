# AGENTS.md

## Build

Configure (VS 2022 / MSVC v143, x64):

```
cmake -B build -S . -G "Visual Studio 17 2022" -A x64 -T v143
```

Build:

```
cmake --build build --config Release
cmake --build build --config Debug
```

Default task in `.vscode/tasks.json` runs configure then Release build.

## CMake options

- `ENABLE_CUDA` (default `ON`) — links CUDA 11.8 + TensorRT + ONNX GPU provider libs and defines `USE_CUDA`. Pass `-DENABLE_CUDA=OFF` for CPU-only builds.
- `BUILD_TEST` (default `ON`) — builds all test executables under `test/`.

## Dependencies (hardcoded paths)

All third-party libs live under `G:/3thirdparty/`:

| Dependency | Path |
|---|---|
| OpenCV 4.90 | `G:/3thirdparty/opencv/build` |
| ONNX Runtime | `G:/3thirdparty/onnxruntime` |
| TensorRT | `G:/3thirdparty/tensorrt` |
| Paddle Inference | `G:/3thirdparty/paddle_inference` |
| CUDA | `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.8` |

Runtime DLLs from these dirs must be on `PATH` to run any executable. See `.vscode/launch.json` for the required PATH entries.

## Architecture

```
include/JHDeepCore.h      ← public API header (JHDeepCore namespace)
src/
  ai_platform/             ← primary API layer (PIMPL pattern)
    JHDeepCore.cpp         ← pImpl wrappers for all task classes
    jhdeepcore_inference/  ← ONNX session management (base + factory)
    jhdeepcore_utils/      ← config_loader, device_utils
    jhdeepcore_classify/   ← ClassifierImpl
    jhdeepcore_detect/     ← DetectorImpl
    jhdeepcore_segment/    ← SegmenterImpl
    jhdeepcore_instance_segment/ ← InstanceSegmenterImpl
    jhdeepcore_ocr/        ← OCRRecognizerImpl
  cv_infer/                ← legacy/low-level inference modules
    yolo_inference.*       ← YOLO detection
    cls_inference.*        ← classification
    ocr_inference.*        ← OCR
    penma_rec_inference.*  ← plate/label recognition
    penma_rec_dll.*        ← shared DLL export (uses .def file)
  nisco_project/           ← business-specific service modules
    dabang_jiguang_service ← OCR service (label det → char det → OCR pipeline)
  third_party/             ← cpp-httplib, json.hpp
```

Two build targets:
- `jhcv_lib` — static library containing all source
- `penma_rec_dll` — shared library wrapping penma recognition, exports via `penma_rec_dll.def`

## Conventions

- C++17, MSVC runtime (`MultiThreaded` / `MultiThreadedDebug`).
- `/utf-8` compile flag is applied to `ai_platform` and `nisco_project` sources (they contain Chinese characters). New source files with non-ASCII literals must be added to the `set_source_files_properties` block in `src/CMakeLists.txt`.
- `cv_infer` sources do **not** get `/utf-8` — keep them ASCII.
- All task classes use PIMPL (pImpl idiom) to hide ONNX/Paddle details from the public header.
- yaml-cpp is linked statically (`YAML_CPP_STATIC_DEFINE`).

## Test executables

No test framework. Each subdirectory under `test/` has a standalone `main.cpp` that runs a specific inference task. They all link against `jhcv_lib` and require model files + images to run (not committed; see `.gitignore`).

## Known gotchas

- `build/`, `build_cpu/`, `build_projects/` are in `.gitignore` but may exist locally with stale VS project files — don't trust their contents.
- `images/` and `models/` are gitignored. Tests and debug configs reference files under these dirs; they must be supplied manually.
- CMakeLists.txt hardcodes `opencv_world490.lib` — if OpenCV version changes, update the lib name in both root `CMakeLists.txt:17` and anywhere else it's referenced.

## Required post-change workflow

This workflow is mandatory whenever an agent actually changes project code in this repository. Do not mark a task complete until every applicable step below has succeeded.

**Issue tracking is out of scope: never read, write, create, commit or push any `issue-tracking` repository** (e.g. `issues.md` / `resolved.md`). That includes the historical macOS path `/Users/wangsen/Documents/GitHub/issue-tracking`. Only this project repository is touched.

### Scope and safety

- Only commit changes that were actually completed. Do not include planned, speculative, or attempted-only work.
- Do not stage unrelated user changes. Stage explicit paths only; never use `git add .` or `git add -A` without first proving every included change belongs to the current task.
- Before each commit, inspect `git status --short` and the relevant staged and unstaged diffs. Use `git diff` and `git diff --cached` to verify the exact contents.
- Never create an empty or meaningless commit. If no project code was changed, do not commit.

### Required sequence

1. Finish the requested project-code change and run the relevant formatter, build, tests, or other verification available in the current environment.
2. **Obtain explicit user approval for the completed change first** (present a concise summary/diff; per the approval gate in `CLAUDE.md`, do not commit or push without it). Then inspect the diff, stage only files belonging to the task, inspect the staged diff, and commit the project change.
3. Push the commit only when the user asked for it, and report the full commit hash (`git rev-parse HEAD`) plus actual verification results in the final response.
4. Confirm the working tree has no task-related uncommitted changes before reporting completion.

### Commit messages

- Use a concise Conventional Commit-style subject such as `fix(scope): ...`, `feat(scope): ...`, `refactor(scope): ...`, `test(scope): ...`, or `docs(scope): ...`.
- Subjects must describe the actual change; avoid generic messages such as `update`, `changes`, `AI update`, or `fix issue`.
