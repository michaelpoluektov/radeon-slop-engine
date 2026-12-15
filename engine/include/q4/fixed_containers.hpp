// engine/include/q4/fixed_containers.hpp - Embedded-grade, zero-heap fixed-capacity containers.
//
// Drop-in fixed-capacity replacements for small/bounded std::vector and std::deque sites across
// hot paths (PLE reader, direct-IO queues, speculative tree/draft helpers, batch metadata).
//   - Inline aligned storage (no operator new / malloc, O(1) default construction without zeroing).
//   - Strict C++17 & C++20 compatibility (.cu HIP/CUDA and .cpp host translation units).
//   - Full support for trivial, non-trivial, non-default-constructible, and move-only T.
//   - Overflow-safe: try_* methods return bool; unchecked push/emplace/resize/assign abort loudly
//     rather than silently corrupting memory (compatible with -fno-exceptions).
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <new>
#include <type_traits>
#include <utility>

namespace strata::q4lite {

namespace detail {

[[noreturn]] inline void fixed_overflow(const char* what, size_t got, size_t cap) noexcept {
    std::fprintf(stderr, "[q4/fixed_containers] %s overflow (requested=%zu capacity=%zu)\n", what, got, cap);
    std::abort();
}

}  // namespace detail

// -----------------------------------------------------------------------------
// FixedVec<T, N>: inline fixed-capacity contiguous vector (0 heap allocations).
// -----------------------------------------------------------------------------
template <typename T, size_t N>
class FixedVec {
    static_assert(N > 0, "FixedVec capacity N must be > 0");

public:
    using value_type = T;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;

    static constexpr size_t max_capacity = N;

    FixedVec() noexcept = default;

    explicit FixedVec(size_t count) : FixedVec() {
        resize(count);
    }

    FixedVec(size_t count, const T& value) : FixedVec() {
        assign(count, value);
    }

    FixedVec(std::initializer_list<T> init) : FixedVec() {
        if (init.size() > N) detail::fixed_overflow("FixedVec::init_list", init.size(), N);
        for (const T& v : init) {
            ::new (raw_slot(size_)) T(v);
            ++size_;
        }
    }

    template <typename InputIt, typename std::enable_if<!std::is_integral<InputIt>::value, int>::type = 0>
    FixedVec(InputIt first, InputIt last) : FixedVec() {
        assign(first, last);
    }

    FixedVec(const FixedVec& other) noexcept(std::is_nothrow_copy_constructible<T>::value) : FixedVec() {
        for (size_t i = 0; i < other.size_; ++i) {
            ::new (raw_slot(size_)) T(*other.slot_ptr(i));
            ++size_;
        }
    }

    FixedVec(FixedVec&& other) noexcept(std::is_nothrow_move_constructible<T>::value) : FixedVec() {
        for (size_t i = 0; i < other.size_; ++i) {
            ::new (raw_slot(size_)) T(std::move(*other.slot_ptr(i)));
            ++size_;
        }
        other.clear();
    }

    FixedVec& operator=(const FixedVec& other) noexcept(std::is_nothrow_copy_constructible<T>::value &&
                                                        std::is_nothrow_copy_assignable<T>::value) {
        if (this == &other) return *this;
        const size_t common = size_ < other.size_ ? size_ : other.size_;
        for (size_t i = 0; i < common; ++i) {
            *slot_ptr(i) = *other.slot_ptr(i);
        }
        if (other.size_ > size_) {
            for (size_t i = size_; i < other.size_; ++i) {
                ::new (raw_slot(size_)) T(*other.slot_ptr(i));
                ++size_;
            }
        } else {
            truncate_to(other.size_);
        }
        return *this;
    }

    FixedVec& operator=(FixedVec&& other) noexcept(std::is_nothrow_move_constructible<T>::value &&
                                                   std::is_nothrow_move_assignable<T>::value) {
        if (this == &other) return *this;
        const size_t common = size_ < other.size_ ? size_ : other.size_;
        for (size_t i = 0; i < common; ++i) {
            *slot_ptr(i) = std::move(*other.slot_ptr(i));
        }
        if (other.size_ > size_) {
            for (size_t i = size_; i < other.size_; ++i) {
                ::new (raw_slot(size_)) T(std::move(*other.slot_ptr(i)));
                ++size_;
            }
        } else {
            truncate_to(other.size_);
        }
        other.clear();
        return *this;
    }

    ~FixedVec() noexcept {
        clear();
    }

    // ---- Capacity ----
    constexpr size_t size() const noexcept { return size_; }
    constexpr size_t capacity() const noexcept { return N; }
    constexpr size_t max_size() const noexcept { return N; }
    constexpr bool empty() const noexcept { return size_ == 0; }
    constexpr bool full() const noexcept { return size_ == N; }

    // ---- Element access ----
    T* data() noexcept { return size_ ? slot_ptr(0) : reinterpret_cast<T*>(storage_); }
    const T* data() const noexcept { return size_ ? slot_ptr(0) : reinterpret_cast<const T*>(storage_); }

    T& operator[](size_t i) noexcept {
        assert(i < size_);
        return *slot_ptr(i);
    }
    const T& operator[](size_t i) const noexcept {
        assert(i < size_);
        return *slot_ptr(i);
    }

    T& front() noexcept {
        assert(size_ > 0);
        return *slot_ptr(0);
    }
    const T& front() const noexcept {
        assert(size_ > 0);
        return *slot_ptr(0);
    }

    T& back() noexcept {
        assert(size_ > 0);
        return *slot_ptr(size_ - 1);
    }
    const T& back() const noexcept {
        assert(size_ > 0);
        return *slot_ptr(size_ - 1);
    }

    iterator begin() noexcept { return data(); }
    iterator end() noexcept { return data() + size_; }
    const_iterator begin() const noexcept { return data(); }
    const_iterator end() const noexcept { return data() + size_; }
    const_iterator cbegin() const noexcept { return data(); }
    const_iterator cend() const noexcept { return data() + size_; }

    // ---- Modifiers ----
    void clear() noexcept {
        truncate_to(0);
    }

    template <typename... Args>
    bool try_emplace_back(Args&&... args) noexcept(std::is_nothrow_constructible<T, Args...>::value) {
        if (size_ >= N) return false;
        ::new (raw_slot(size_)) T(std::forward<Args>(args)...);
        ++size_;
        return true;
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) noexcept(std::is_nothrow_constructible<T, Args...>::value) {
        if (size_ >= N) detail::fixed_overflow("FixedVec::emplace_back", size_ + 1, N);
        T* p = ::new (raw_slot(size_)) T(std::forward<Args>(args)...);
        ++size_;
        return *p;
    }

    bool try_push_back(const T& v) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        return try_emplace_back(v);
    }
    bool try_push_back(T&& v) noexcept(std::is_nothrow_move_constructible<T>::value) {
        return try_emplace_back(std::move(v));
    }

    void push_back(const T& v) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        (void)emplace_back(v);
    }
    void push_back(T&& v) noexcept(std::is_nothrow_move_constructible<T>::value) {
        (void)emplace_back(std::move(v));
    }

    void pop_back() noexcept {
        assert(size_ > 0);
        --size_;
        if constexpr (!std::is_trivially_destructible<T>::value) {
            slot_ptr(size_)->~T();
        }
    }

    void resize(size_t count) noexcept(std::is_nothrow_default_constructible<T>::value) {
        if (count > N) detail::fixed_overflow("FixedVec::resize", count, N);
        if (count < size_) {
            truncate_to(count);
        } else {
            while (size_ < count) {
                ::new (raw_slot(size_)) T();
                ++size_;
            }
        }
    }

    void resize(size_t count, const T& value) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        if (count > N) detail::fixed_overflow("FixedVec::resize", count, N);
        if (count < size_) {
            truncate_to(count);
        } else {
            while (size_ < count) {
                ::new (raw_slot(size_)) T(value);
                ++size_;
            }
        }
    }

    void assign(size_t count, const T& value) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        if (count > N) detail::fixed_overflow("FixedVec::assign", count, N);
        clear();
        for (size_t i = 0; i < count; ++i) {
            ::new (raw_slot(size_)) T(value);
            ++size_;
        }
    }

    template <typename InputIt, typename std::enable_if<!std::is_integral<InputIt>::value, int>::type = 0>
    void assign(InputIt first, InputIt last) {
        clear();
        for (; first != last; ++first) {
            if (size_ >= N) detail::fixed_overflow("FixedVec::assign(range)", size_ + 1, N);
            ::new (raw_slot(size_)) T(*first);
            ++size_;
        }
    }

    iterator erase(const_iterator pos) noexcept(std::is_nothrow_move_assignable<T>::value) {
        const size_t idx = static_cast<size_t>(pos - cbegin());
        assert(idx < size_);
        for (size_t i = idx + 1; i < size_; ++i) {
            *slot_ptr(i - 1) = std::move(*slot_ptr(i));
        }
        pop_back();
        return data() + idx;
    }

    // O(1) unordered removal by swapping with back().
    void erase_swap(size_t idx) noexcept(std::is_nothrow_move_assignable<T>::value) {
        assert(idx < size_);
        if (idx + 1 < size_) {
            *slot_ptr(idx) = std::move(*slot_ptr(size_ - 1));
        }
        pop_back();
    }

    void swap(FixedVec& other) noexcept(std::is_nothrow_move_constructible<T>::value &&
                                        std::is_nothrow_swappable<T>::value) {
        if (this == &other) return;
        using std::swap;
        const size_t common = size_ < other.size_ ? size_ : other.size_;
        for (size_t i = 0; i < common; ++i) {
            swap(*slot_ptr(i), *other.slot_ptr(i));
        }
        if (size_ < other.size_) {
            for (size_t i = common; i < other.size_; ++i) {
                ::new (raw_slot(size_)) T(std::move(*other.slot_ptr(i)));
                ++size_;
            }
            other.truncate_to(common);
        } else if (other.size_ < size_) {
            for (size_t i = common; i < size_; ++i) {
                ::new (other.raw_slot(other.size_)) T(std::move(*slot_ptr(i)));
                ++other.size_;
            }
            truncate_to(common);
        }
    }

    bool operator==(const FixedVec& other) const noexcept {
        if (size_ != other.size_) return false;
        for (size_t i = 0; i < size_; ++i) {
            if (!(*slot_ptr(i) == *other.slot_ptr(i))) return false;
        }
        return true;
    }

    bool operator!=(const FixedVec& other) const noexcept { return !(*this == other); }

private:
    void* raw_slot(size_t i) noexcept { return storage_ + i * sizeof(T); }

    T* slot_ptr(size_t i) noexcept {
        return std::launder(reinterpret_cast<T*>(storage_ + i * sizeof(T)));
    }
    const T* slot_ptr(size_t i) const noexcept {
        return std::launder(reinterpret_cast<const T*>(storage_ + i * sizeof(T)));
    }

    void truncate_to(size_t new_size) noexcept {
        if constexpr (!std::is_trivially_destructible<T>::value) {
            while (size_ > new_size) {
                --size_;
                slot_ptr(size_)->~T();
            }
        } else {
            size_ = new_size;
        }
    }

    alignas(T) unsigned char storage_[N * sizeof(T)];
    size_t size_ = 0;
};

// -----------------------------------------------------------------------------
// FixedRing<T, N>: inline power-of-two double-ended circular buffer (0 heap).
// Uses monotonic uint32_t head_/tail_ so all N slots are usable with wrap-safe
// O(1) push/pop at both ends.
// -----------------------------------------------------------------------------
template <typename T, size_t N>
class FixedRing {
    static_assert(N > 0 && (N & (N - 1)) == 0, "FixedRing capacity N must be a power of two");
    static_assert(N <= (size_t(1) << 31), "FixedRing capacity N exceeds uint32_t monotonic index range");

public:
    using value_type = T;
    using size_type = size_t;
    using reference = T&;
    using const_reference = const T&;

    static constexpr size_t max_capacity = N;

    FixedRing() noexcept = default;

    FixedRing(const FixedRing& other) noexcept(std::is_nothrow_copy_constructible<T>::value) : FixedRing() {
        const size_t n = other.size();
        for (size_t i = 0; i < n; ++i) {
            ::new (raw_slot(tail_ & kMask)) T(other[i]);
            ++tail_;
        }
    }

    FixedRing(FixedRing&& other) noexcept(std::is_nothrow_move_constructible<T>::value) : FixedRing() {
        const size_t n = other.size();
        for (size_t i = 0; i < n; ++i) {
            ::new (raw_slot(tail_ & kMask)) T(std::move(other[i]));
            ++tail_;
        }
        other.clear();
    }

    FixedRing& operator=(const FixedRing& other) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        if (this == &other) return *this;
        clear();
        const size_t n = other.size();
        for (size_t i = 0; i < n; ++i) {
            ::new (raw_slot(tail_ & kMask)) T(other[i]);
            ++tail_;
        }
        return *this;
    }

    FixedRing& operator=(FixedRing&& other) noexcept(std::is_nothrow_move_constructible<T>::value) {
        if (this == &other) return *this;
        clear();
        const size_t n = other.size();
        for (size_t i = 0; i < n; ++i) {
            ::new (raw_slot(tail_ & kMask)) T(std::move(other[i]));
            ++tail_;
        }
        other.clear();
        return *this;
    }

    ~FixedRing() noexcept {
        clear();
    }

    // ---- Capacity ----
    constexpr size_t size() const noexcept { return static_cast<size_t>(tail_ - head_); }
    constexpr size_t capacity() const noexcept { return N; }
    constexpr size_t max_size() const noexcept { return N; }
    constexpr bool empty() const noexcept { return head_ == tail_; }
    constexpr bool full() const noexcept { return static_cast<size_t>(tail_ - head_) == N; }

    // ---- Element access ----
    T& front() noexcept {
        assert(!empty());
        return *slot_ptr(head_ & kMask);
    }
    const T& front() const noexcept {
        assert(!empty());
        return *slot_ptr(head_ & kMask);
    }

    T& back() noexcept {
        assert(!empty());
        return *slot_ptr((tail_ - 1u) & kMask);
    }
    const T& back() const noexcept {
        assert(!empty());
        return *slot_ptr((tail_ - 1u) & kMask);
    }

    T& operator[](size_t i) noexcept {
        assert(i < size());
        return *slot_ptr((head_ + static_cast<uint32_t>(i)) & kMask);
    }
    const T& operator[](size_t i) const noexcept {
        assert(i < size());
        return *slot_ptr((head_ + static_cast<uint32_t>(i)) & kMask);
    }

    // ---- Modifiers ----
    void clear() noexcept {
        if constexpr (!std::is_trivially_destructible<T>::value) {
            while (head_ != tail_) {
                slot_ptr(head_ & kMask)->~T();
                ++head_;
            }
        }
        head_ = 0;
        tail_ = 0;
    }

    template <typename... Args>
    bool try_emplace_back(Args&&... args) noexcept(std::is_nothrow_constructible<T, Args...>::value) {
        if (full()) return false;
        ::new (raw_slot(tail_ & kMask)) T(std::forward<Args>(args)...);
        ++tail_;
        return true;
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) noexcept(std::is_nothrow_constructible<T, Args...>::value) {
        if (full()) detail::fixed_overflow("FixedRing::emplace_back", size() + 1, N);
        T* p = ::new (raw_slot(tail_ & kMask)) T(std::forward<Args>(args)...);
        ++tail_;
        return *p;
    }

    bool try_push_back(const T& v) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        return try_emplace_back(v);
    }
    bool try_push_back(T&& v) noexcept(std::is_nothrow_move_constructible<T>::value) {
        return try_emplace_back(std::move(v));
    }

    void push_back(const T& v) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        (void)emplace_back(v);
    }
    void push_back(T&& v) noexcept(std::is_nothrow_move_constructible<T>::value) {
        (void)emplace_back(std::move(v));
    }

    template <typename... Args>
    bool try_emplace_front(Args&&... args) noexcept(std::is_nothrow_constructible<T, Args...>::value) {
        if (full()) return false;
        const uint32_t next_head = head_ - 1u;
        ::new (raw_slot(next_head & kMask)) T(std::forward<Args>(args)...);
        head_ = next_head;
        return true;
    }

    template <typename... Args>
    T& emplace_front(Args&&... args) noexcept(std::is_nothrow_constructible<T, Args...>::value) {
        if (full()) detail::fixed_overflow("FixedRing::emplace_front", size() + 1, N);
        const uint32_t next_head = head_ - 1u;
        T* p = ::new (raw_slot(next_head & kMask)) T(std::forward<Args>(args)...);
        head_ = next_head;
        return *p;
    }

    bool try_push_front(const T& v) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        return try_emplace_front(v);
    }
    bool try_push_front(T&& v) noexcept(std::is_nothrow_move_constructible<T>::value) {
        return try_emplace_front(std::move(v));
    }

    void push_front(const T& v) noexcept(std::is_nothrow_copy_constructible<T>::value) {
        (void)emplace_front(v);
    }
    void push_front(T&& v) noexcept(std::is_nothrow_move_constructible<T>::value) {
        (void)emplace_front(std::move(v));
    }

    void pop_front() noexcept {
        assert(!empty());
        if constexpr (!std::is_trivially_destructible<T>::value) {
            slot_ptr(head_ & kMask)->~T();
        }
        ++head_;
    }

    void pop_back() noexcept {
        assert(!empty());
        --tail_;
        if constexpr (!std::is_trivially_destructible<T>::value) {
            slot_ptr(tail_ & kMask)->~T();
        }
    }

    bool try_pop_front(T& out) noexcept(std::is_nothrow_move_assignable<T>::value) {
        if (empty()) return false;
        T* p = slot_ptr(head_ & kMask);
        out = std::move(*p);
        if constexpr (!std::is_trivially_destructible<T>::value) {
            p->~T();
        }
        ++head_;
        return true;
    }

    bool try_pop_back(T& out) noexcept(std::is_nothrow_move_assignable<T>::value) {
        if (empty()) return false;
        --tail_;
        T* p = slot_ptr(tail_ & kMask);
        out = std::move(*p);
        if constexpr (!std::is_trivially_destructible<T>::value) {
            p->~T();
        }
        return true;
    }

private:
    static constexpr uint32_t kMask = static_cast<uint32_t>(N - 1);

    void* raw_slot(uint32_t idx) noexcept { return storage_ + static_cast<size_t>(idx) * sizeof(T); }

    T* slot_ptr(uint32_t idx) noexcept {
        return std::launder(reinterpret_cast<T*>(storage_ + static_cast<size_t>(idx) * sizeof(T)));
    }
    const T* slot_ptr(uint32_t idx) const noexcept {
        return std::launder(reinterpret_cast<const T*>(storage_ + static_cast<size_t>(idx) * sizeof(T)));
    }

    alignas(T) unsigned char storage_[N * sizeof(T)];
    uint32_t head_ = 0;
    uint32_t tail_ = 0;
};

}  // namespace strata::q4lite
