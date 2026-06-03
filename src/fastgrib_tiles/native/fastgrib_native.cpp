#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

namespace {

uint32_t be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

uint64_t be64(const uint8_t* p) {
    uint64_t hi = be32(p);
    uint64_t lo = be32(p + 4);
    return (hi << 32) | lo;
}

int grib_signed_i16(const uint8_t* p) {
    const int raw = (int(p[0]) << 8) | int(p[1]);
    const int magnitude = raw & 0x7fff;
    return (raw & 0x8000) ? -magnitude : magnitude;
}

float be_float32(const uint8_t* p) {
    uint32_t raw = be32(p);
    float value;
    std::memcpy(&value, &raw, sizeof(float));
    return value;
}

struct MMapFile {
#ifdef _WIN32
    HANDLE file_handle = INVALID_HANDLE_VALUE;
    HANDLE mapping_handle = nullptr;
#else
    int fd = -1;
#endif
    size_t size = 0;
    const uint8_t* data = nullptr;

    explicit MMapFile(const std::string& path) {
#ifdef _WIN32
        file_handle = CreateFileA(
            path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr
        );
        if (file_handle == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("failed to open " + path);
        }
        LARGE_INTEGER file_size;
        if (!GetFileSizeEx(file_handle, &file_size) || file_size.QuadPart < 0) {
            CloseHandle(file_handle);
            throw std::runtime_error("failed to stat " + path);
        }
        size = static_cast<size_t>(file_size.QuadPart);
        mapping_handle = CreateFileMappingA(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping_handle == nullptr) {
            CloseHandle(file_handle);
            throw std::runtime_error("failed to create file mapping " + path);
        }
        void* mapped = MapViewOfFile(mapping_handle, FILE_MAP_READ, 0, 0, 0);
        if (mapped == nullptr) {
            CloseHandle(mapping_handle);
            CloseHandle(file_handle);
            throw std::runtime_error("failed to map view " + path);
        }
        data = static_cast<const uint8_t*>(mapped);
#else
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("failed to open " + path);
        }
        struct stat st {};
        if (fstat(fd, &st) != 0) {
            close(fd);
            throw std::runtime_error("failed to stat " + path);
        }
        size = static_cast<size_t>(st.st_size);
        void* mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("failed to mmap " + path);
        }
        data = static_cast<const uint8_t*>(mapped);
#endif
    }

    ~MMapFile() {
#ifdef _WIN32
        if (data != nullptr) {
            UnmapViewOfFile(data);
        }
        if (mapping_handle != nullptr) {
            CloseHandle(mapping_handle);
        }
        if (file_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(file_handle);
        }
#else
        if (data != nullptr) {
            munmap(const_cast<uint8_t*>(data), size);
        }
        if (fd >= 0) {
            close(fd);
        }
#endif
    }

    MMapFile(const MMapFile&) = delete;
    MMapFile& operator=(const MMapFile&) = delete;
};

std::string target_id(int discipline, int category, int parameter, int first_surface_type, int first_surface_value) {
    if (discipline == 10 && category == 0 && parameter == 14) return "wave_mwd";
    if (discipline == 10 && category == 0 && parameter == 3) return "wave_swh";
    if (discipline == 0 && category == 2 && parameter == 2 && first_surface_type == 103 && first_surface_value == 10) return "wind_10u";
    if (discipline == 0 && category == 2 && parameter == 3 && first_surface_type == 103 && first_surface_value == 10) return "wind_10v";
    if (discipline == 10 && category == 1 && parameter == 2) return "current_u";
    if (discipline == 10 && category == 1 && parameter == 3) return "current_v";
    return "";
}

py::dict parse_message(const std::string& path, const uint8_t* base, size_t file_size, size_t message_offset, size_t message_index) {
    if (message_offset + 16 > file_size || std::memcmp(base + message_offset, "GRIB", 4) != 0) {
        throw std::runtime_error("invalid GRIB message offset");
    }
    const int discipline = int(base[message_offset + 6]);
    const uint64_t message_length = be64(base + message_offset + 8);
    const size_t message_end = message_offset + static_cast<size_t>(message_length);
    if (message_end > file_size || message_length < 20) {
        throw std::runtime_error("invalid GRIB message length");
    }

    size_t section3_offset = 0, section3_length = 0;
    size_t section4_offset = 0, section4_length = 0;
    size_t section5_offset = 0, section5_length = 0;
    size_t section6_offset = 0, section6_length = 0;
    size_t section7_offset = 0, section7_length = 0;
    int category = -1;
    int parameter = -1;
    int first_surface_type = -1;
    int first_surface_value = 0;
    int ni = 0;
    int nj = 0;
    uint32_t number_of_data_points = 0;
    uint32_t number_of_values = 0;
    int bits_per_value = -1;
    int bitmap_present = 0;
    float reference_value = 0.0f;
    int binary_scale_factor = 0;
    int decimal_scale_factor = 0;

    size_t pos = message_offset + 16;
    while (pos + 5 <= message_end) {
        if (pos + 4 <= message_end && std::memcmp(base + pos, "7777", 4) == 0) {
            break;
        }
        const uint32_t length = be32(base + pos);
        const int section_number = int(base[pos + 4]);
        if (length < 5 || pos + length > message_end) {
            throw std::runtime_error("invalid GRIB section length");
        }
        const uint8_t* sec = base + pos;
        if (section_number == 3) {
            section3_offset = pos;
            section3_length = length;
            if (length >= 40) {
                number_of_data_points = be32(sec + 6);
                ni = int(be32(sec + 30));
                nj = int(be32(sec + 34));
            }
        } else if (section_number == 4) {
            section4_offset = pos;
            section4_length = length;
            if (length >= 12) {
                category = int(sec[9]);
                parameter = int(sec[10]);
            }
            if (length >= 28) {
                first_surface_type = int(sec[22]);
                first_surface_value = int(be32(sec + 24));
            }
        } else if (section_number == 5) {
            section5_offset = pos;
            section5_length = length;
            if (length >= 23) {
                number_of_values = be32(sec + 5);
                reference_value = be_float32(sec + 11);
                binary_scale_factor = grib_signed_i16(sec + 15);
                decimal_scale_factor = grib_signed_i16(sec + 17);
                bits_per_value = int(sec[19]);
            }
        } else if (section_number == 6) {
            section6_offset = pos;
            section6_length = length;
            if (length >= 6) {
                bitmap_present = (sec[5] == 0) ? 1 : 0;
            }
        } else if (section_number == 7) {
            section7_offset = pos;
            section7_length = length;
        }
        pos += length;
    }

    py::dict out;
    out["sourceFile"] = path;
    out["messageIndex"] = message_index;
    out["messageOffset"] = message_offset;
    out["messageLength"] = static_cast<size_t>(message_length);
    out["discipline"] = discipline;
    out["parameterCategory"] = category;
    out["parameterNumber"] = parameter;
    out["firstSurfaceType"] = first_surface_type;
    out["firstSurfaceValue"] = first_surface_value;
    out["targetId"] = target_id(discipline, category, parameter, first_surface_type, first_surface_value);
    out["Ni"] = ni;
    out["Nj"] = nj;
    out["numberOfDataPoints"] = number_of_data_points;
    out["numberOfValues"] = number_of_values;
    out["bitsPerValue"] = bits_per_value;
    out["referenceValue"] = reference_value;
    out["binaryScaleFactor"] = binary_scale_factor;
    out["decimalScaleFactor"] = decimal_scale_factor;
    out["bitmapPresent"] = bitmap_present;
    out["section3Offset"] = section3_offset;
    out["section3Length"] = section3_length;
    out["section4Offset"] = section4_offset;
    out["section4Length"] = section4_length;
    out["section5Offset"] = section5_offset;
    out["section5Length"] = section5_length;
    out["section6Offset"] = section6_offset;
    out["section6Length"] = section6_length;
    out["section7Offset"] = section7_offset;
    out["section7Length"] = section7_length;
    out["section7PayloadOffset"] = section7_offset ? section7_offset + 5 : 0;
    out["section7PayloadLength"] = section7_length >= 5 ? section7_length - 5 : 0;
    return out;
}

}  // namespace

py::list index_file(const std::string& path, bool only_targets) {
    MMapFile file(path);
    py::list messages;
    size_t pos = 0;
    size_t message_index = 0;
    while (pos + 16 <= file.size) {
        const uint8_t* found = nullptr;
        for (size_t scan = pos; scan + 4 <= file.size; ++scan) {
            if (std::memcmp(file.data + scan, "GRIB", 4) == 0) {
                found = file.data + scan;
                break;
            }
        }
        if (found == nullptr) {
            break;
        }
        const size_t message_offset = found - file.data;
        if (message_offset + 16 > file.size) {
            break;
        }
        const uint64_t message_length = be64(file.data + message_offset + 8);
        if (message_length < 20 || message_offset + message_length > file.size) {
            pos = message_offset + 4;
            continue;
        }
        py::dict message = parse_message(path, file.data, file.size, message_offset, message_index + 1);
        const std::string target = py::cast<std::string>(message["targetId"]);
        if (!only_targets || !target.empty()) {
            messages.append(message);
        }
        message_index += 1;
        pos = message_offset + static_cast<size_t>(message_length);
    }
    return messages;
}

py::array_t<int64_t> bitmap_indices(const std::string& path, size_t section6_offset, size_t section6_length, size_t full_grid_cells) {
    MMapFile file(path);
    if (section6_offset + section6_length > file.size || section6_length < 6) {
        throw std::runtime_error("invalid section 6 range");
    }
    const uint8_t* sec = file.data + section6_offset;
    if (sec[5] != 0) {
        return py::array_t<int64_t>(0);
    }
    const uint8_t* bits = sec + 6;
    const size_t bit_bytes = section6_length - 6;
    std::vector<int64_t> indices;
    indices.reserve(full_grid_cells);
    for (size_t byte_i = 0; byte_i < bit_bytes; ++byte_i) {
        const uint8_t byte = bits[byte_i];
        for (int bit = 7; bit >= 0; --bit) {
            const size_t idx = byte_i * 8 + size_t(7 - bit);
            if (idx >= full_grid_cells) {
                break;
            }
            if ((byte >> bit) & 1U) {
                indices.push_back(static_cast<int64_t>(idx));
            }
        }
    }
    py::array_t<int64_t> out(indices.size());
    auto mutable_out = out.mutable_unchecked<1>();
    for (size_t i = 0; i < indices.size(); ++i) {
        mutable_out(i) = indices[i];
    }
    return out;
}

PYBIND11_MODULE(fastgrib_native, m) {
    m.doc() = "Native mmap-based GRIB2 index helpers for selected Spire layers";
    m.def("index_file", &index_file, py::arg("path"), py::arg("only_targets") = true);
    m.def(
        "bitmap_indices",
        &bitmap_indices,
        py::arg("path"),
        py::arg("section6_offset"),
        py::arg("section6_length"),
        py::arg("full_grid_cells")
    );
}
