// os_file.hpp - the few file and memory calls the model loader needs, for Windows and Linux.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#endif

namespace trex::os {

struct MemoryStatus {
    uint64_t available_ram = 0;
    uint64_t available_commit = 0; // how much more may be allocated at all
};

#ifdef _WIN32

using File = HANDLE;
inline const File NO_FILE = INVALID_HANDLE_VALUE;

inline File open_read(const std::string& path) {
    return CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN,
                       nullptr);
}
inline void close_file(File f) { CloseHandle(f); }
inline bool file_size(File f, uint64_t& size) {
    LARGE_INTEGER s{};
    if (!GetFileSizeEx(f, &s)) return false;
    size = static_cast<uint64_t>(s.QuadPart);
    return true;
}
inline bool read_at(File f, uint64_t off, uint8_t* dst, size_t len) {
    while (len > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len, 256u << 20));
        LARGE_INTEGER pos;
        pos.QuadPart = static_cast<LONGLONG>(off);
        DWORD got = 0;
        if (!SetFilePointerEx(f, pos, nullptr, FILE_BEGIN) || !ReadFile(f, dst, chunk, &got, nullptr) || got == 0) {
            return false;
        }
        dst += got;
        off += got;
        len -= got;
    }
    return true;
}
// Maps [off, off + len) read-only. The pages stay file-backed, so they cost no commit charge
// and the system can drop them when RAM runs short.
inline uint8_t* map_region(File f, uint64_t off, size_t len, void** view_base, size_t* view_len) {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const uint64_t base = off - off % si.dwAllocationGranularity;
    const size_t lead = static_cast<size_t>(off - base);
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) return nullptr;
    void* v = MapViewOfFile(m, FILE_MAP_READ, static_cast<DWORD>(base >> 32),
                            static_cast<DWORD>(base & 0xFFFFFFFFu), lead + len);
    CloseHandle(m); // the view keeps the mapping object alive
    if (!v) return nullptr;
    *view_base = v;
    *view_len = lead + len;
    return static_cast<uint8_t*>(v) + lead;
}
inline void unmap_region(void* view_base, size_t) { UnmapViewOfFile(view_base); }
inline uint8_t* alloc_pages(size_t len) {
    return static_cast<uint8_t*>(VirtualAlloc(nullptr, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
}
inline void free_pages(void* p, size_t) { VirtualFree(p, 0, MEM_RELEASE); }
inline void prefetch(void* p, size_t len) {
    WIN32_MEMORY_RANGE_ENTRY range{ p, len };
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
}
inline MemoryStatus memory_status() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    GlobalMemoryStatusEx(&ms);
    return { ms.ullAvailPhys, ms.ullAvailPageFile };
}
inline unsigned long last_error() { return GetLastError(); }

#else

using File = int;
inline const File NO_FILE = -1;

inline File open_read(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    return fd;
}
inline void close_file(File f) { ::close(f); }
inline bool file_size(File f, uint64_t& size) {
    struct stat st{};
    if (fstat(f, &st) != 0) return false;
    size = static_cast<uint64_t>(st.st_size);
    return true;
}
inline bool read_at(File f, uint64_t off, uint8_t* dst, size_t len) {
    while (len > 0) {
        const ssize_t got = ::pread(f, dst, std::min<size_t>(len, 256u << 20), static_cast<off_t>(off));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        dst += got;
        off += static_cast<uint64_t>(got);
        len -= static_cast<size_t>(got);
    }
    return true;
}
inline uint8_t* map_region(File f, uint64_t off, size_t len, void** view_base, size_t* view_len) {
    const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const uint64_t base = off - off % page;
    const size_t lead = static_cast<size_t>(off - base);
    void* v = mmap(nullptr, lead + len, PROT_READ, MAP_PRIVATE, f, static_cast<off_t>(base));
    if (v == MAP_FAILED) return nullptr;
    *view_base = v;
    *view_len = lead + len;
    return static_cast<uint8_t*>(v) + lead;
}
inline void unmap_region(void* view_base, size_t view_len) { munmap(view_base, view_len); }
inline uint8_t* alloc_pages(size_t len) {
    void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : static_cast<uint8_t*>(p);
}
inline void free_pages(void* p, size_t len) { munmap(p, len); }
inline void prefetch(void* p, size_t len) {
    const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t base = reinterpret_cast<uintptr_t>(p) & ~(page - 1);
    madvise(reinterpret_cast<void*>(base), reinterpret_cast<uintptr_t>(p) - base + len, MADV_WILLNEED);
}
inline MemoryStatus memory_status() {
    MemoryStatus m;
    // MemAvailable counts page cache that can be dropped; sysinfo's "free" does not.
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) m.available_ram = kb * 1024ull;
        }
        std::fclose(f);
    }
    struct sysinfo si{};
    uint64_t swap = 0;
    if (sysinfo(&si) == 0) {
        swap = static_cast<uint64_t>(si.freeswap) * si.mem_unit;
        if (!m.available_ram) m.available_ram = static_cast<uint64_t>(si.freeram) * si.mem_unit;
    }
    m.available_commit = m.available_ram + swap;
    return m;
}
inline unsigned long last_error() { return static_cast<unsigned long>(errno); }

#endif

} // namespace trex::os
