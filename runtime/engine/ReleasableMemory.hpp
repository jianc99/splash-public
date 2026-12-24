#pragma once

#include "model/WeightMemory.hpp"

#include <algorithm>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::engine {

// What the engine gives back while idle, restored in this order: the weights' images; the step scratch, whose
// constants read them; the expert store, whose chunks take what the scratch leaves; the ANE split's program.
class ReleasableMemory final : public model::WeightMemory {
public:
  // `release` returns whether it unloaded the program; `restore` never throws, but stops a split that fails to load.
  struct Split final {
    std::function<bool()> release;
    std::function<void()> restore;
  };

  // `store` is null without streamed weights.
  ReleasableMemory(model::WeightMemory *images, model::WeightMemory *store, std::optional<Split> split)
      : images_(images), store_(store), split_(std::move(split)) {
    if (!images_) throw std::invalid_argument("releasable memory without the weights' images");
    order();
  }

  // Called once, by the runtime, which is built after the images; null where it has none.
  void addStepScratch(model::WeightMemory *scratch) {
    if (std::exchange(scratchGiven_, true)) throw std::logic_error("the runtime's step scratch was given twice");
    scratch_ = scratch;
    order();
  }

  [[nodiscard]] bool released() const noexcept override {
    return std::ranges::any_of(parts_, &model::WeightMemory::released);
  }
  void release() override {
    for (model::WeightMemory *part : parts_) part->release();
    if (!splitReleased_)
      splitReleased_ = split_ && split_->release();
  }
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override {
    // With nothing released the first part refuses; a part stays released until its last image is written.
    auto part = std::ranges::find_if(parts_, &model::WeightMemory::released);
    if (part == parts_.end() && !splitReleased_) part = parts_.begin();
    if (part != parts_.end())
      return (*part)->restore(admit) && !released() && !splitReleased_;
    splitReleased_ = false;
    split_->restore();
    return true;
  }
  [[nodiscard]] bool writing() const noexcept override {
    return std::ranges::any_of(parts_, &model::WeightMemory::writing);
  }
  void setCompletionNotifier(std::function<void()> notifier) override {
    for (model::WeightMemory *part : parts_) part->setCompletionNotifier(notifier);
  }

private:
  void order() {
    parts_.clear();
    for (model::WeightMemory *part : {images_, scratch_, store_})
      if (part) parts_.push_back(part);
  }

  model::WeightMemory *images_ = nullptr, *scratch_ = nullptr, *store_ = nullptr;
  bool scratchGiven_ = false;
  std::vector<model::WeightMemory *> parts_;
  std::optional<Split> split_;
  bool splitReleased_ = false;
};

} // namespace splash::engine
