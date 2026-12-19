// SPDX-FileCopyrightText: 2026 Bernard Ladenthin
//
// SPDX-License-Identifier: MIT

#pragma once

// A file the library writes for its caller -- a quantized model, an importance matrix, a trained model --
// written under a name of its own next to the target and renamed over it once the writer succeeded:
//
//   * a writer that fails or is interrupted part way leaves the target as it was: no half-written file under
//     its name (llama-quant refuses inside its tensor loop after it has written the header and the first
//     tensors), and a file of that name that was there before is still there;
//   * the target may be the file of a model this process has mapped: written in place, its truncation took
//     the mapped pages away and the next read of the weights was a SIGBUS. A rename leaves the old file to
//     whoever maps it on POSIX; Windows refuses to replace a mapped file, which is an error and no crash.
//
// A target that exists and is not a regular file (/dev/null, a pipe) is written in place: there is nothing
// to rename over. A target that is a symbolic link is written through, as a stream opened on it would be:
// the file it names (resolved link by link, also when it does not exist yet) is the one replaced, and the
// link stays. The replaced file keeps its permission bits. Paths are UTF-8 (std::filesystem::u8path, the
// active code page would be read on Windows).

#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

namespace jllama {

// Whether a and b name the same existing file (std::filesystem::equivalent: a hard link or another
// spelling of the path is the same file). False when either does not exist.
inline bool same_file(const std::string &a, const std::string &b) {
    if (a.empty() || b.empty()) {
        return false;
    }
    std::error_code ec;
    const bool same = std::filesystem::equivalent(std::filesystem::u8path(a), std::filesystem::u8path(b), ec);
    return !ec && same;
}

class staged_output {
  public:
    explicit staged_output(std::string target) : target_(std::move(target)) {
        std::error_code ec;
        const std::filesystem::path path = std::filesystem::u8path(target_);
        const auto status = std::filesystem::status(path, ec);
        in_place_ = !ec && std::filesystem::exists(status) && !std::filesystem::is_regular_file(status);
        if (in_place_) {
            write_path_ = path;
            final_path_ = path;
            return;
        }
        final_path_ = resolve_links(path);
        // in the directory of the file replaced, so that the rename stays on one file system; the name starts
        // with that file's, so that a temporary file a crashed process left behind is found next to it
        static std::atomic<unsigned long long> counter{0};
        const auto stamp = static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count());
        const std::string suffix = ".jllama-part-" + std::to_string(stamp) + "-" + std::to_string(++counter);
        write_path_ = final_path_.parent_path() / std::filesystem::u8path(staged_name(final_path_, suffix));
    }
    staged_output(const staged_output &) = delete;
    staged_output &operator=(const staged_output &) = delete;
    ~staged_output() {
        if (!committed_ && !in_place_) {
            std::error_code ec;
            std::filesystem::remove(write_path_, ec);
        }
    }

    // where the writer writes (UTF-8)
    std::string path() const {
        const auto u8 = write_path_.u8string(); // std::u8string from C++20 on
        return std::string(u8.begin(), u8.end());
    }
    // whether the target is no regular file and is written in place (nothing to check or rename)
    bool in_place() const { return in_place_; }

    // Renames the written file over the target. Throws std::runtime_error naming the target when the
    // writer left no file or the rename failed (the target is then as it was).
    void commit() {
        if (in_place_) {
            committed_ = true;
            return;
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(write_path_, ec)) {
            throw std::runtime_error("could not write '" + target_ + "'");
        }
        // the file replaced keeps its permission bits (a read-only model stays read-only)
        const auto replaced = std::filesystem::status(final_path_, ec);
        if (!ec && std::filesystem::is_regular_file(replaced)) {
            std::filesystem::permissions(write_path_, replaced.permissions(), std::filesystem::perm_options::replace,
                                         ec);
        }
        std::filesystem::rename(write_path_, final_path_, ec);
        if (ec) {
            throw std::runtime_error("could not replace '" + target_ + "': " + ec.message());
        }
        committed_ = true;
    }

  private:
    // The longest start of the UTF-8 text s of at most max_bytes bytes that ends at a character boundary.
    static std::string utf8_prefix(const std::string &s, std::size_t max_bytes) {
        if (s.size() <= max_bytes) {
            return s;
        }
        std::size_t keep = max_bytes;
        while (keep > 0 && (static_cast<unsigned char>(s[keep]) & 0xC0) == 0x80) {
            --keep; // s[keep] continues the character before it: cut in front of that character
        }
        return s.substr(0, keep);
    }

    // The number of UTF-16 code units the UTF-8 text s takes: what Windows counts in a name and a path.
    static std::size_t utf16_units(const std::string &s) {
        std::size_t units = 0;
        for (const char c : s) {
            const auto byte = static_cast<unsigned char>(c);
            if ((byte & 0xC0) != 0x80) {
                units += byte >= 0xF0 ? 2 : 1; // a four-byte sequence is a surrogate pair
            }
        }
        return units;
    }

    // The staged file's name: the start of the target's name and the suffix. A file system takes names of
    // 255 bytes (ext4, XFS, APFS; NTFS 255 UTF-16 code units, which 255 bytes of UTF-8 never exceed), and
    // Windows opens a path of 260 UTF-16 code units or more only where long paths are enabled for the
    // process. A target's name of that length plus the suffix (about 30 bytes) was a name or a path the
    // target's own was not, and every write of a legal output name of more than ~220 bytes failed. The
    // target's name is cut, at a character, until the staged name fits both; a target whose own path is that
    // long already gets no shorter staged path than the suffix alone.
    static std::string staged_name(const std::filesystem::path &target, const std::string &suffix) {
        static constexpr std::size_t max_name_bytes = 255;
        static constexpr std::size_t max_path_units = 259; // MAX_PATH (260) holds the terminating NUL
        const auto name_u8 = target.filename().u8string(); // std::u8string from C++20 on
        const std::string name(name_u8.begin(), name_u8.end());
        std::string kept = utf8_prefix(name, max_name_bytes > suffix.size() ? max_name_bytes - suffix.size() : 0);
        std::error_code ec;
        const std::filesystem::path absolute = std::filesystem::absolute(target, ec);
        if (!ec) {
            const auto whole_u8 = absolute.u8string();
            const std::size_t target_units = utf16_units(std::string(whole_u8.begin(), whole_u8.end()));
            if (target_units <= max_path_units) {
                const std::size_t directory_units = target_units - utf16_units(name);
                while (!kept.empty() && directory_units + utf16_units(kept) + suffix.size() > max_path_units) {
                    kept = utf8_prefix(kept, kept.size() - 1);
                }
            }
        }
        return kept + suffix;
    }

    // The file a path names once its symbolic links are followed, link by link, so that a link to a file
    // that does not exist yet resolves too (std::filesystem::canonical requires the file to exist). A loop
    // of links stops after 40 steps and replaces the last one reached, which the rename then reports.
    static std::filesystem::path resolve_links(std::filesystem::path path) {
        std::error_code ec;
        for (int step = 0; step < 40; ++step) {
            if (!std::filesystem::is_symlink(std::filesystem::symlink_status(path, ec)) || ec) {
                break;
            }
            const std::filesystem::path link = std::filesystem::read_symlink(path, ec);
            if (ec) {
                break;
            }
            path = link.is_absolute() ? link : path.parent_path() / link;
        }
        return path;
    }

    std::string target_;
    std::filesystem::path write_path_;
    std::filesystem::path final_path_;
    bool in_place_ = false;
    bool committed_ = false;
};

} // namespace jllama
